"""Daily "price above $X" markets in the last minute before Binance's noon close: python scripts/noon_close.py run|report

"Will the price of Bitcoin be above $86,000 on November 12?" settles on the close of one Binance one-minute candle
at noon New York time ($71M traded in six weeks, BTC and ETH). The close is one public number at one known second.

For every such market whose strike was within 1.5% of the price at noon (the rest are long priced):
  before the close  d seconds before, with the Binance price of that second P, the strike K and sigma the standard
                    deviation of one-second returns over the ten minutes before: z = ln(P/K) / (sigma * sqrt(d)).
                    If |z| >= 4 the side the price is on is taken as sure.
  after the close   the side is known.
  the trade         0.5 s later, from the recorded book: every offer for that side at 99c (and 97c) or less, taker
                    fee paid, held to resolution. A side that flipped in the last seconds loses the stake.
"""
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from polybt import book, config, bookarchive

OUT = config.DATA / "noon_close.jsonl"
Q = re.compile(r"^Will the price of (Bitcoin|Ethereum) be above \$([\d,\.]+) on (\w+) (\d+)\?$")
SYMBOL, ET = {"Bitcoin": "BTCUSDT", "Ethereum": "ETHUSDT"}, ZoneInfo("America/New_York")
MONTHS = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}
BEFORE, AFTER, Z, NEAR, LATENCY = (60, 30, 10, 5, 3, 2, 1), (0, 0.5, 1.5, 4.5, 29.5), 4.0, 0.015, 0.5
S = book.SCALE


def closes(symbol: str, day: str) -> pd.Series:
    """Binance one-second closes of one UTC day, indexed by the second each candle ENDS (the price at that time)."""
    path = config.DATA / "binance" / f"{symbol}-1s-{day}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://data.binance.vision/data/spot/daily/klines/{symbol}/1s/{symbol}-1s-{day}.zip", timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[0, 4])
    unit = 10**6 if k[0].iloc[0] > 10**14 else 10**3
    return pd.Series(k[4].to_numpy(float), index=(k[0] // unit).to_numpy(np.int64) + 1)


def zscore(px: pd.Series, t: int, strike: float, left: int) -> float:
    """How many standard deviations of the remaining `left` seconds the price at t stands from the strike."""
    r = np.diff(np.log(px.loc[t - 600:t].to_numpy()))
    return float(np.log(px.loc[t] / strike) / (max(r.std(), 1e-7) * np.sqrt(left)))


def take(state, yes: bool, fee: float, cap: float) -> tuple:
    """(shares, cost with fee, best price) buying every offer for one side at `cap` or less; No is bought from the Yes bids."""
    offers = ([(q / S, s) for q, s in state[1]] if yes else [((S - q) / S, s) for q, s in state[0]]) if state else []
    got = [(q, s) for q, s in offers if q <= cap + 1e-9]
    return sum(s for _, s in got), sum(s * (q + fee * q * (1 - q)) for q, s in got), (offers[0][0] if offers else None)


def run():
    M = pd.read_parquet(config.DATA / "markets.parquet")
    M = M.assign(q=M.question.map(lambda s: Q.match(s or ""))).dropna(subset=["q"])
    M = M[M.closed_at >= pd.Timestamp("2026-05-28", tz="UTC")]
    done = {r["market_id"] for r in config.read_jsonl(OUT)}
    todo = []
    for r in M.itertuples():
        if str(r.market_id) in done:
            continue
        asset, num, mon, d = r.q.groups()
        noon = int(pd.Timestamp(year=2026, month=MONTHS[mon], day=int(d), hour=12, tz=ET).timestamp())
        px = closes(SYMBOL[asset], pd.Timestamp(noon, unit="s").strftime("%Y-%m-%d"))
        rec = {"market_id": str(r.market_id), "question": r.question, "asset": asset, "strike": float(num.replace(",", "")), "noon": noon,
               "at_noon": float(px.loc[noon]), "at_noon_plus_60": float(px.loc[noon + 60]), "fee": float(r.fee_rate or 0)}
        todo.append((r, rec, px))
    print("markets", len(M), "| to do", len(todo), flush=True)
    sess = requests.Session()

    def gamma(mid):
        m = sess.get(f"https://gamma-api.polymarket.com/markets/{mid}", timeout=60).json()
        p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        return (p[0] > .5) if p and max(p) > .99 else None

    def files(x):
        r, rec, _ = x
        if abs(rec["at_noon"] / rec["strike"] - 1) > NEAR:
            return None
        return bookarchive.l2_paths(r.token_a, (rec["noon"] - 300) * 10**6, (rec["noon"] + 120) * 10**6)

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(3) as pool:      # the files download ahead of the reading
        for (r, rec, px), paths in zip(todo, pool.map(files, todo)):
            rec.update(yes_won=gamma(r.market_id), status="far" if paths is None else "no book")
            l2 = book.load_l2(paths) if paths else None
            if l2:
                rec.update(status="ok", at={})
                for close in (rec["noon"], rec["noon"] + 60):               # both readings of "closing at 12:00"; the report keeps the one that settles
                    yes_true = px.loc[close] > rec["strike"]
                    moments = [(f"-{d}", close - d, zscore(px, close - d, rec["strike"], d)) for d in BEFORE] + [(f"+{d}", close + d, None) for d in AFTER]
                    states = book.book_states(l2, [int((t + LATENCY) * 1e6) for _, t, _ in moments])
                    for (label, t, z), st in zip(moments, states):
                        side = bool(yes_true) if z is None else (z > 0)
                        a99, a97 = take(st, side, rec["fee"], .99), take(st, side, rec["fee"], .97)
                        rec["at"][f"{close - rec['noon']}{label}"] = {"z": z, "yes": side, "right": bool(side == yes_true), "best": a99[2],
                                                                    "sh99": a99[0], "cost99": a99[1], "sh97": a97[0], "cost97": a97[1]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if rec["status"] != "far":
                a = rec.get("at", {}).get("0-5", {})
                print(f"{r.question[:58]:58s} {rec['status']:8s} won {rec['yes_won']!s:5s} noon {rec['at_noon']:.2f} +60 {rec['at_noon_plus_60']:.2f} | 5 s before: z {a.get('z') or 0:6.1f} best {a.get('best')}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    R = R[R.yes_won.notna()]
    a, b = (R.at_noon > R.strike) == R.yes_won.astype(bool), (R.at_noon_plus_60 > R.strike) == R.yes_won.astype(bool)
    print(f"markets {len(R)} {R.status.value_counts().to_dict()} | settled as the price AT noon says: {int(a.sum())} | as the price at 12:01:00 says: {int(b.sum())}")
    close = 0 if a.sum() >= b.sum() else 60
    wrong = R[~(a if close == 0 else b)]
    print(f"taking the close as noon + {close} s; markets it does not explain: {len(wrong)}", wrong.question.tolist()[:6])
    ok = R[R.status == "ok"].copy()
    ok["day"] = pd.to_datetime(ok.noon, unit="s").dt.strftime("%m-%d") + ok.asset
    for cap in ("99", "97"):
        rows = []
        for label in [f"-{d}" for d in BEFORE] + [f"+{d}" for d in AFTER]:
            X = pd.DataFrame([x[f"{close}{label}"] for x in ok["at"]], index=ok.index)
            sure = X if label[0] == "+" else X[X.z.abs() >= Z]
            pnl = np.where(sure.right, sure[f"sh{cap}"] - sure[f"cost{cap}"], -sure[f"cost{cap}"])
            ev = pd.Series(pnl, index=sure.index).groupby(ok.day.loc[sure.index]).sum()
            boot = [ev.sample(len(ev), replace=True, random_state=i).sum() for i in range(2000)] if len(ev) else [0]
            rows.append({"seconds from the close": label, "markets sure": len(sure), "sure and wrong": int((~sure.right).sum()), "with offers": int((sure[f"cost{cap}"] > 0).sum()),
                         "spent": sure[f"cost{cap}"].sum(), "pnl": pnl.sum(), "lost $": pnl[pnl < 0].sum(), "largest": pnl.max() if len(pnl) else 0,
                         "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5)})
        print(f"\nbuy every offer for the sure side at {cap}c or less, 0.5 s later, held to resolution (|z| >= {Z:g} before the close):")
        print(pd.DataFrame(rows).round(0).to_string(index=False))
    for label in ("-10", "-3"):
        X = pd.DataFrame([x[f"{close}{label}"] for x in ok["at"]], index=ok.index)
        X["pnl"] = np.where(X.right, X.sh99 - X.cost99, -X.cost99)
        X["band"] = pd.cut(X.z.abs(), [0, 1, 2, 3, 4, 6, 10, 1e9])
        print(f"\n{label[1:]} s before the close, by |z| (99c cap):")
        print(X.groupby("band", observed=True).agg(markets=("pnl", "size"), wrong=("right", lambda s: int((~s).sum())), spent=("cost99", "sum"), pnl=("pnl", "sum")).round(0).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
