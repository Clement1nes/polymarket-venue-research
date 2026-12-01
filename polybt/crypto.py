"""Do Polymarket's 15-minute "Bitcoin Up or Down" books lag the spot price by more than the fee?

The one fast public feed this project can get for free: Binance's one-second BTCUSDT prices
(data.binance.vision). Each market pays "Up" if Chainlink's 60-second average BTC/USD price at the end of its 15
minutes is at or above the one at the start. (The market text reads as if the average of the whole 15 minutes
counted. It does not: on 2026-11-10 "last 60 s against the 60 s before the start" reproduces Polymarket's
settlement of all 96 markets from Binance prices, the 15-minute average only 82.) A fair price follows from the spot:

  price at the start = average of the 60 s before it
  final value        = average of the last 60 s, about Normal(spot now, (sigma * spot)^2 * (remaining - 40))
                       until the last minute, when the seconds already in the average are known

with sigma the standard deviation of one-second returns over the previous 30 minutes. All of it is known at the
second of the decision. RULES, fixed before any P&L was seen (2026-11-17):
  - a signal is fair - ask - taker fee >= MIN_EDGE (2c), from 30 s after the start to 30 s before the end;
  - the order is sent with the limit that kept that edge and reaches the book `latency` seconds later; it fills
    only at the best offer then standing, only for the size there, up to USD;
  - one order a market and side a minute; every fill is held to Polymarket's own settlement;
  - controls: the same rule on prices 10 s and 30 s old. If old prices earn the same, it is the model, not speed.
CHANGED AFTER THE FIRST RUN (and so a new experiment): the first run, on 2026-11-10, used the 15-minute-average
reading of the rule and is kept as reports/crypto15_nov10_average_rule.md. 2026-11-10 is therefore development
data for the corrected rule; the test is on days not looked at before.
What this cannot know: Binance is not Chainlink (the model's error is paid for in the realised P&L, not assumed
away), and other traders' reaction to our orders.
"""
import io
import json
import zipfile
from math import erf, sqrt

import numpy as np
import pandas as pd
import requests

from . import arb, config

USD = 100.0
LATENCIES_S = (1, 3, 6)
STALE_S = (10, 30)
WINDOW_S, VOL_S, COOLDOWN_S, SKIP_S = 900, 1800, 60, 30
_phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))


def binance_1s(day: str) -> pd.Series:
    """BTCUSDT close of each second of one UTC day, indexed by the second at which it was known (the kline's end)."""
    path = config.DATA / "binance" / f"BTCUSDT-1s-{day}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-{day}.zip", timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[0, 4])
    unit = 10**6 if k[0].iloc[0] > 10**14 else 10**3          # Binance switched spot files from ms to microseconds in 2025
    return pd.Series(k[4].to_numpy(float), index=(k[0] // unit + 1).to_numpy(np.int64))


def markets(day: str) -> pd.DataFrame:
    """The 96 fifteen-minute BTC markets that start on one UTC day, with how Polymarket settled each."""
    path = config.DATA / f"crypto15_{day}.parquet"
    if path.exists() and "token_down" in (cached := pd.read_parquet(path)).columns:
        return cached
    t0 = int(pd.Timestamp(day, tz="UTC").timestamp())
    rows = []
    for start in range(t0, t0 + 86400, WINDOW_S):
        r = requests.get("https://gamma-api.polymarket.com/markets", params={"slug": f"btc-updown-15m-{start}", "closed": "true"}, timeout=30)
        for m in r.json() if r.ok else []:
            tokens, prices, fee = json.loads(m["clobTokenIds"]), json.loads(m["outcomePrices"]), m.get("feeSchedule") or {}
            if json.loads(m["outcomes"]) == ["Up", "Down"] and set(prices) == {"0", "1"}:
                rows.append({"market_id": m["id"], "start": start, "token_up": tokens[0], "token_down": tokens[1], "up_won": prices[0] == "1",
                             "rebate_rate": float(fee.get("rebateRate", 0)),
                             "fee_rate": float(fee.get("rate", 0)) if m.get("feesEnabled") else 0.0, "volume": float(m.get("volumeNum") or 0)})
    d = pd.DataFrame(rows)
    d.to_parquet(path)
    return d


def fair_up(spot: np.ndarray, vol_1s: np.ndarray) -> np.ndarray:
    """spot, vol_1s: 961 values, from 60 s before the start (index 60 is the start) to the end. Fair probability of
    "Up" at each second 1..899 of the window (901 values, NaN at the ends)."""
    s0 = spot[1:61].mean()
    w, v = spot[60:], vol_1s[60:]
    i = np.arange(WINDOW_S + 1)
    rem = WINDOW_S - i
    known = np.cumsum(np.where(i > WINDOW_S - 60, w, 0.0))     # sum of the seconds of the last minute already seen
    last = rem <= 60
    mean = np.where(last, (known + rem * w) / 60, w)
    sd = w * v * np.where(last, rem / 60 * np.sqrt(rem / 3), np.sqrt(np.maximum(rem - 40, 0)))
    out = np.full(WINDOW_S + 1, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[1:-1] = _phi(((mean - s0) / np.where(sd > 0, sd, np.nan))[1:-1])
    return out


def trade_market(fair: np.ndarray, top: np.ndarray, fee_rate: float, up_won: bool, latency: int) -> list[dict]:
    """fair, top (ask, ask size, bid, bid size of the Up token) by second of the window. Orders by the rules above."""
    out = []
    quotes = {"up": (top[0], top[1], fair, up_won), "down": (1 - top[2], top[3], 1 - fair, not up_won)}
    for side, (ask, size, f, won) in quotes.items():
        cost = ask + fee_rate * ask * (1 - ask)
        o_ask, o_size = quotes["down" if side == "up" else "up"][:2]      # the other side, for the fade (see `report`)
        next_ok = 0
        for i in range(SKIP_S, WINDOW_S - SKIP_S):
            j = i + latency
            if i < next_ok or not (f[i] - cost[i] >= config.MIN_EDGE):
                continue
            next_ok = i + COOLDOWN_S
            rec = {"side": side, "second": i, "fair": float(f[i]), "ask_seen": float(ask[i]), "filled": False, "pnl": 0.0, "spent": 0.0}
            if j < WINDOW_S and f[i] - cost[j] >= config.MIN_EDGE and size[j] > 0:      # the offer then standing is within our limit
                shares = min(size[j], USD / ask[j])
                spent = shares * cost[j]
                rec.update(filled=True, px=float(ask[j]), shares=float(shares), spent=float(spent), won=bool(won), pnl=float(shares * won - spent))
            if j < WINDOW_S and o_size[j] > 0 and o_ask[j] == o_ask[j]:
                shares = min(o_size[j], USD / o_ask[j])
                spent = shares * (o_ask[j] + fee_rate * o_ask[j] * (1 - o_ask[j]))
                rec.update(fade_spent=float(spent), fade_pnl=float(shares * (not won) - spent))
            out.append(rec)
    return out


def run(days: list[str]) -> pd.DataFrame:
    """Every order of every variant, for the markets of the given days. Resumable (data/crypto15.jsonl, one line a market)."""
    path = config.DATA / "crypto15.jsonl"
    done = {r["market_id"] for r in config.read_jsonl(path)}
    with config.open_jsonl(path) as out:
        for day in days:
            prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            px = pd.concat([binance_1s(prev), binance_1s(day), binance_1s((pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")).iloc[:1000]])
            px = px[~px.index.duplicated()]
            vol = np.log(px).diff().rolling(VOL_S).std()
            for m in markets(day).itertuples():
                if m.market_id in done:
                    continue
                secs = np.arange(m.start, m.start + WINDOW_S + 1)
                hist = np.arange(m.start - 60, m.start + WINDOW_S + 1)
                rec = {"market_id": m.market_id, "day": day, "start": m.start, "up_won": bool(m.up_won), "orders": [], "status": "ok"}
                top = arb.tops(m.token_up, secs * 10**6)
                if top is None or not px.index.isin(hist).sum() == len(hist):
                    rec["status"] = "no book" if top is None else "spot price missing"
                else:
                    live = fair_up(px.reindex(hist).to_numpy(), vol.reindex(hist).to_numpy())
                    for lag in (0,) + STALE_S:
                        f = np.r_[np.full(lag, np.nan), live[:len(live) - lag]]      # the fair price as it stood `lag` seconds ago
                        for L in LATENCIES_S if lag == 0 else (1,):
                            rec["orders"] += [{"variant": f"latency {L}s" if lag == 0 else f"prices {lag}s old, latency 1s", **o}
                                              for o in trade_market(f, top, m.fee_rate, m.up_won, L)]
                    mid = (top[0] + top[2]) / 2
                    ok = np.isfinite(live) & np.isfinite(mid)
                    rec.update(quoted_seconds=int(ok.sum()), mean_abs_gap=float(np.abs(live - mid)[ok].mean()) if ok.any() else None)
                out.write(json.dumps(rec) + "\n")
                out.flush()
    recs = [r for r in config.read_jsonl(path) if r["day"] in days]
    return pd.DataFrame(recs)


def report(d: pd.DataFrame, name: str) -> str:
    ok = d[d.status == "ok"]
    o = pd.DataFrame([{"market_id": r.market_id, **x} for r in ok.itertuples() for x in r.orders])
    rng = np.random.default_rng(7)
    rows = []
    for v, g in o.groupby("variant", sort=False):
        f = g[g.filled]
        per = f.groupby("market_id").agg(p=("pnl", "sum"), c=("spent", "sum"))
        pick = rng.integers(0, max(len(per), 1), (4000, max(len(per), 1)))
        boot = per.p.to_numpy()[pick].sum(1) / per.c.to_numpy()[pick].sum(1) if len(per) else np.array([np.nan])
        rows.append({"variant": v, "orders": len(g), "filled": len(f), "markets": len(per), "spent": f.spent.sum(), "avg_price": (f.px * f.shares).sum() / f.shares.sum() if len(f) else np.nan,
                     "avg_fair": f.fair.mean(), "win_rate": f.won.mean() if len(f) else np.nan, "pnl": f.pnl.sum(),
                     "return": f.pnl.sum() / f.spent.sum() if len(f) else np.nan, "ci_lo": np.nanpercentile(boot, 2.5), "ci_hi": np.nanpercentile(boot, 97.5)})
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    out = [f"# 15-minute Bitcoin markets against Binance's one-second prices: {name}\n",
           f"{len(ok)} markets traded of {len(d)} ({d[d.status != 'ok'].status.value_counts().to_dict()} left out). The model's fair "
           f"price and Polymarket's mid differ by {ok.mean_abs_gap.mean():.3f} on average. ${USD:.0f} an order at the best offer, "
           "taker fee paid, held to settlement. `return` = profit over money spent; the interval resamples markets.\n", fmt(pd.DataFrame(rows))]
    if "fade_spent" in o.columns:
        # The fade: every time the rule sends an order, buy the OTHER side at its best offer instead. Added after the
        # development day showed the rule losing; it only counts if it holds on days not yet looked at.
        frows = []
        for v, g in o.dropna(subset=["fade_spent"]).groupby("variant", sort=False):
            per = g.groupby("market_id").agg(p=("fade_pnl", "sum"), c=("fade_spent", "sum"))
            pick = rng.integers(0, len(per), (4000, len(per)))
            boot = per.p.to_numpy()[pick].sum(1) / per.c.to_numpy()[pick].sum(1)
            frows.append({"variant": v, "orders": len(g), "markets": len(per), "spent": g.fade_spent.sum(), "win_rate": (g.fade_pnl > 0).mean(),
                          "pnl": g.fade_pnl.sum(), "return": g.fade_pnl.sum() / g.fade_spent.sum(),
                          "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5), "markets_in_profit": (per.p > 0).mean()})
        out += ["## The fade: buying the other side at the same moment\n", fmt(pd.DataFrame(frows))]
    o.to_parquet(config.DATA / f"crypto15_orders_{name}.parquet")
    path = config.ROOT / "reports" / f"crypto15_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)


# ---- the other side of those trades: what resting orders kept ----------------------------------------------------

def maker_side(days: list[str]) -> pd.DataFrame:
    """Every recorded trade inside each market's 15 minutes, from the resting order's side, settled as Polymarket
    settled it. No model and no simulated fill: these trades happened. `maker_pnl` excludes the rebate."""
    from . import maker
    rows = []
    for day in days:
        for m in markets(day).itertuples():
            day_of = pd.Timestamp(m.start, unit="s").strftime("%Y-%m-%d")
            t = maker.tape(m.token_up, m.token_down, day_of)
            t = t[(t.ts >= m.start * 10**6) & (t.ts < (m.start + WINDOW_S) * 10**6)]
            if not len(t):
                continue
            taker_per_share = np.where(t.side > 0, m.up_won - t.price, t.price - m.up_won)   # bought Up at p, or Down at 1-p
            paid = np.where(t.side > 0, t.price, 1 - t.price) * t.shares                     # what the taker paid
            rows.append(pd.DataFrame({"market_id": m.market_id, "day": day, "second": (t.ts // 10**6 - m.start).to_numpy(), "taker_paid": paid,
                                      "maker_staked": t.shares.to_numpy() - paid,             # the resting side put up the rest of each $1
                                      "maker_pnl": -taker_per_share * t.shares.to_numpy(),
                                      "fee": m.fee_rate * (t.price * (1 - t.price) * t.shares).to_numpy(), "rebate_rate": m.rebate_rate,
                                      "taker_price": np.where(t.side > 0, t.price, 1 - t.price)}))
    return pd.concat(rows, ignore_index=True)


def maker_table(t: pd.DataFrame, by: str) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for k, g in t.groupby(by, observed=True):
        per = g.groupby("market_id").agg(p=("maker_pnl", "sum"), c=("maker_staked", "sum"))
        pick = rng.integers(0, len(per), (2000, len(per)))
        boot = per.p.to_numpy()[pick].sum(1) / per.c.to_numpy()[pick].sum(1)
        rows.append({by: k, "trades": len(g), "markets": len(per), "taker_paid": g.taker_paid.sum(), "maker_staked": g.maker_staked.sum(),
                     "maker_pnl": g.maker_pnl.sum(), "return": g.maker_pnl.sum() / g.maker_staked.sum(), "ci_lo": np.percentile(boot, 2.5),
                     "ci_hi": np.percentile(boot, 97.5), "rebate": (g.fee * g.rebate_rate).sum(), "fees_takers_paid": g.fee.sum()})
    return pd.DataFrame(rows)
