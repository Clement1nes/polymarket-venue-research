"""Quoting the 5-minute Bitcoin markets from the back of the queue: python scripts/btc5m_quotes.py run|report
(needs BOOK_ARCHIVE_KEY for the recorded books; Binance ticks are free)

The rules are in README.md, "quoting the 5-minute Bitcoin book from the back of the queue", written before the run.
In short: 50 shares at the best bid and the best offer, re-priced every 50 ms, each order and cancel landing L
later; an optional guard pulls the side that Binance's last second says is about to be run over; fills as in
`polybt/maker.py` (back of the queue, trades at the price work it off, a trade through it fills it).
"""
import io
import json
import sys
import time
import zipfile
from math import pi, sqrt

import numpy as np
import pandas as pd
import requests

from polybt import book, config, maker, bookarchive

DAY, STEP_US, WINDOW_S = "2026-11-25", 50_000, 300
LATENCIES = (1, 4, 10, 20)                                    # in 50 ms steps: 0.05, 0.2, 0.5 and 1 s
SHARES, CAP, LOW, HIGH, START_S, STOP_S, GUARD = 50.0, 200.0, 500, 9500, 5, 15, 0.005
HORIZONS = (20, 100, 600)                                     # markouts 1, 5 and 30 s after a fill
OUT = config.DATA / "btc5m_quotes.jsonl"


def binance_ticks(day: str) -> tuple:
    """(microsecond time, price) of every BTCUSDT trade on Binance that UTC day."""
    path = config.DATA / "binance" / f"BTCUSDT-aggTrades-{day}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip", timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[1, 5])
    k = k[pd.to_numeric(k[5], errors="coerce").notna()].astype(float)              # some files carry a header row
    t = k[5].to_numpy(np.int64)
    return t * (1 if t[0] > 10**14 else 1000), k[1].to_numpy()


def cached(name: str, day: str, fetch) -> tuple:
    path = config.DATA / name / f"BTCUSD-trades-{day}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fetch(day), columns=["t", "price"]).drop_duplicates().sort_values("t").to_parquet(path)
    d = pd.read_parquet(path)
    return d.t.to_numpy(np.int64), d.price.to_numpy(float)


def get(url: str, params: dict):
    for attempt in range(10):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r
        except requests.RequestException:                      # a dropped connection is retried like a refusal
            pass
        time.sleep(1.5 * (attempt + 1))                        # public limits: wait and ask again
    raise RuntimeError(f"{url} kept failing")


def coinbase_trades(day: str) -> list:
    """(microsecond time, price) of every BTC-USD trade on Coinbase that UTC day, paged backwards by trade id."""
    url, us = "https://api.exchange.coinbase.com/products/BTC-USD/trades", lambda s: int(pd.Timestamp(s).value // 1000)      # noqa: E731
    first, end = us(f"{day}T00:00:00Z"), us(f"{day}T00:00:00Z") + 86400 * 10**6
    page = lambda after: get(url, {"limit": 1000, **({"after": after} if after else {})}).json()                             # noqa: E731  trades with an id below `after`, newest first
    lo, hi = 1, page(None)[0]["trade_id"]
    while hi - lo > 500:                                       # the id just after the day's last trade
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if us(page(mid + 1)[0]["time"]) < end else (lo, mid)
    rows, after = [], hi + 1
    while True:
        p = page(after)
        rows += [(us(x["time"]), float(x["price"])) for x in p]
        if not p or us(p[-1]["time"]) < first:
            return [r for r in rows if first <= r[0] < end]
        after = p[-1]["trade_id"]
        time.sleep(0.12)


def kraken_trades(day: str) -> list:
    """(microsecond time, price) of every XBT/USD trade on Kraken that UTC day."""
    first = int(pd.Timestamp(day, tz="UTC").timestamp())
    rows, since = [], first * 10**9
    while True:
        j = get("https://api.kraken.com/0/public/Trades", {"pair": "XBTUSD", "since": since, "count": 1000}).json()["result"]
        p = next(v for k, v in j.items() if k != "last")
        rows += [(int(float(x[2]) * 1e6), float(x[0])) for x in p]
        if not p or float(p[-1][2]) >= first + 86400 or int(j["last"]) == since:
            return [r for r in rows if r[0] < (first + 86400) * 10**6]
        since = int(j["last"])
        time.sleep(1.1)


TICKS = {"binance": lambda day: binance_ticks(day), "coinbase": lambda day: cached("coinbase", day, coinbase_trades), "kraken": lambda day: cached("kraken", day, kraken_trades)}
SOURCE = "binance"


def implied_move(bt, bp, grid, start_us) -> np.ndarray:
    """At each step: the change in the Up price that Binance's last second implies (the delta of a driftless
    normal model times the last second's log return)."""
    at = lambda t: bp[np.maximum(np.searchsorted(bt, t, side="right") - 1, 0)]     # noqa: E731
    sigma = np.diff(np.log(at(np.arange(start_us - 1800 * 10**6, start_us + 1, 10**6)))).std()
    s, rem = at(grid), np.maximum((start_us + WINDOW_S * 10**6 - grid) / 1e6, 1.0)
    sd = sigma * np.sqrt(rem)
    z = np.log(s / at(start_us)) / sd
    return np.exp(-z * z / 2) / sqrt(2 * pi) / sd * np.log(s / at(grid - 10**6))


def simulate(books, tstep, tside, tpx, tsh, move, L: int, guard: bool, first: int, last: int) -> list:
    """Fills (step, +1 bought / -1 sold, price, shares) of the quote. `books`: per step ({bid price: size},
    {ask price: size}) of the top levels, or None. Trades carry the step by which they have happened, the taker's
    side on the Up book (+1 bought) and an integer price."""
    live, pending, pos, fills, k = {1: None, -1: None}, {1: None, -1: None}, 0.0, [], 0   # live: [price, queue ahead, shares left, step the cancel lands]
    for j, bk in enumerate(books):
        while k < len(tstep) and tstep[k] <= j:                # trades since the last step meet the orders live then
            ours = 1 if tside[k] < 0 else -1                   # a taker's sale meets our bid, a purchase our offer
            q = live[ours]
            if q is not None:
                got = 0.0
                if (tpx[k] < q[0]) if ours > 0 else (tpx[k] > q[0]):
                    got = q[2]                                 # the market ran through the quote
                elif tpx[k] == q[0]:
                    q[1] -= tsh[k]
                    if q[1] < 0:
                        got, q[1] = min(q[2], -q[1]), 0.0
                if got > 0:
                    pos += ours * got
                    fills.append((j, ours, int(q[0]), float(got)))
                    q[2] -= got
                    if q[2] <= 1e-9:
                        live[ours] = None
            k += 1
        for s in (1, -1):                                      # cancels and new orders that land at this step
            q = live[s]
            if q is not None and q[3] is not None and j >= q[3]:
                live[s] = None
            if pending[s] is not None and j >= pending[s][0]:
                P, pending[s] = pending[s][1], None
                if bk is not None:
                    mine, other = (bk[0], bk[1]) if s > 0 else (bk[1], bk[0])
                    if not (other and (P >= min(other) if s > 0 else P <= max(other))):      # a post-only order that would cross is refused
                        best = (max(mine) if s > 0 else min(mine)) if mine else None
                        inside = best is None or (P > best if s > 0 else P < best)
                        live[s] = [P, mine[P] if P in mine else (0.0 if inside else float("inf")), SHARES, None]
        want = {1: None, -1: None}
        if bk is not None and bk[0] and bk[1] and first <= j < last and max(bk[0]) >= LOW and min(bk[1]) <= HIGH:
            if pos < CAP - 1e-9 and (not guard or move[j] > -GUARD):
                want[1] = max(bk[0])
            if pos > -CAP + 1e-9 and (not guard or move[j] < GUARD):
                want[-1] = min(bk[1])
        for s in (1, -1):
            q = live[s]
            if pending[s] is not None or (q is not None and q[3] is not None):
                continue                                       # an order or a cancel of this side is already on its way
            if q is not None and q[0] != want[s]:
                q[3] = j + L
            if want[s] is not None and (q is None or q[0] != want[s]):
                pending[s] = (j + L, want[s])
    return fills


def score(fills, mids, up_won: float, fee: float, rebate: float) -> dict:
    """`fills` as (step, +1 bought / -1 sold, integer price, shares). `mids[j]`: the mid at step j or NaN."""
    r = {"fills": len(fills), "shares": 0.0, "usd": 0.0, "pnl": 0.0, "rebate": 0.0, "pos": 0.0, **{f"mo{h}": 0.0 for h in HORIZONS}}
    for j, ours, P, n in fills:
        px = P / book.SCALE
        for h in HORIZONS:
            later = mids[j + h] if j + h < len(mids) and mids[j + h] == mids[j + h] else up_won
            r[f"mo{h}"] += ours * (later - px) * n
        r["shares"] += n
        r["usd"] += n * px
        r["pos"] += ours * n
        r["pnl"] += ours * n * (up_won - px)
        r["rebate"] += rebate * fee * px * (1 - px) * n
    return r


def top5(bids: dict, asks: dict) -> tuple:
    return {p: bids[p] for p in sorted(bids, reverse=True)[:5]}, {p: asks[p] for p in sorted(asks)[:5]}


def run():
    M = [m for m in config.read_jsonl(config.DATA / "hft_markets.jsonl") if m["kind"] == "crypto up/down 5m" and m["slug"].startswith("btc-") and m["closed"]]
    M = sorted((m for m in M if pd.Timestamp(int(m["slug"].rsplit("-", 1)[1]), unit="s").strftime("%Y-%m-%d") == DAY), key=lambda m: m["slug"])
    done = {r["id"] for r in config.read_jsonl(OUT)}
    bt, bp = TICKS[SOURCE](DAY)
    print("markets", len(M), "| done", len(done), "|", SOURCE, "trades", len(bt), flush=True)
    with config.open_jsonl(OUT) as out:
        for m in M:
            if m["id"] in done:
                continue
            start = int(m["slug"].rsplit("-", 1)[1])
            g = requests.get(f"https://gamma-api.polymarket.com/markets/{m['id']}", timeout=60).json()
            paid, (up, down), fs = json.loads(g["outcomePrices"]), json.loads(g["clobTokenIds"]), g.get("feeSchedule") or {}
            rec = {"id": m["id"], "start": start, "question": m["question"], "status": "ok"}
            grid = np.arange(start * 10**6, (start + WINDOW_S) * 10**6 + 1, STEP_US)
            paths = bookarchive.l2_paths(up, int(grid[0]), int(grid[-1]))
            l2 = book.load_l2(paths) if paths else None
            if not l2 or sorted(paid) != ["0", "1"]:
                rec["status"] = "no book" if not l2 else "not settled"
            else:
                books = book.book_states(l2, grid.tolist(), view=top5)
                mids = np.array([(max(b[0]) + min(b[1])) / 2 / book.SCALE if b and b[0] and b[1] else np.nan for b in books])
                t = maker.tape(up, down, DAY)
                t = t[(t.ts > grid[0]) & (t.ts <= grid[-1])]
                tstep = np.ceil((t.ts.to_numpy() - grid[0]) / STEP_US).astype(int)
                tside, tpx, tsh = t.side.to_numpy(), np.rint(t.price.to_numpy() * book.SCALE).astype(int), t.shares.to_numpy()
                move = implied_move(bt, bp, grid, start * 10**6)
                up_won, fee, rebate = float(paid[0]), float(fs.get("rate") or 0), float(fs.get("rebateRate") or 0)
                first, last = START_S * 10**6 // STEP_US, (WINDOW_S - STOP_S) * 10**6 // STEP_US
                inside = (tstep >= first) & (tstep < last)       # benchmark: every recorded trade in the quoting window, from its resting side
                rec["tape"] = score([(int(j), -int(s), int(p), float(n)) for j, s, p, n in zip(tstep[inside], tside[inside], tpx[inside], tsh[inside])], mids, up_won, fee, rebate)
                rec.update(up_won=up_won, trades=len(t), guard_share=float(np.mean(np.abs(move[first:last]) >= GUARD)),
                           runs={f"{'guard' if gd else 'plain'} {L * STEP_US / 1e6:g}s": score(simulate(books, tstep, tside, tpx, tsh, move, L, gd, first, last), mids, up_won, fee, rebate)
                                 for gd in (False, True) for L in LATENCIES})
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{m['question'][20:]:34s} {rec['status']:8s} trades {rec.get('trades', 0):5d} | plain 0.2s fills {rec.get('runs', {}).get('plain 0.2s', {}).get('fills', 0)}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = [r for r in config.read_jsonl(OUT) if r["status"] == "ok"]
    print(f"markets {len(R)} | Up won {np.mean([r['up_won'] for r in R]):.0%} | trades {sum(r['trades'] for r in R):,} | steps where the guard is on {np.mean([r['guard_share'] for r in R]):.1%}")
    rows = []
    for name in ["tape"] + list(R[0]["runs"]):
        d = pd.DataFrame([r["tape"] if name == "tape" else r["runs"][name] for r in R])
        c = lambda col: 100 * d[col].sum() / d.shares.sum()                                    # noqa: E731  cents a share
        boot = [d.sample(len(d), replace=True, random_state=i) for i in range(2000)]
        net = [100 * (b.mo600.sum() + b.rebate.sum()) / max(b.shares.sum(), 1) for b in boot]
        pnl = [b.pnl.sum() + b.rebate.sum() for b in boot]
        rows.append({"quote": "every recorded trade, resting side" if name == "tape" else name, "fills": int(d.fills.sum()), "usd": d.usd.sum(), "1 s": c("mo20"), "5 s": c("mo100"), "30 s": c("mo600"), "rebate": c("rebate"),
                     "30 s + rebate": c("mo600") + c("rebate"), "95% low": np.percentile(net, 2.5), "95% high": np.percentile(net, 97.5),
                     "settled pnl + rebate": d.pnl.sum() + d.rebate.sum(), "pnl low": np.percentile(pnl, 2.5), "pnl high": np.percentile(pnl, 97.5), "markets up/down": f"{int((d.pnl + d.rebate > 0).sum())} / {int((d.pnl + d.rebate < 0).sum())}"})
    print("\nmarkouts and rebate in cents a share; profit in dollars:")
    print(pd.DataFrame(rows).round({"usd": 0, "1 s": 2, "5 s": 2, "30 s": 2, "rebate": 2, "30 s + rebate": 2, "95% low": 2, "95% high": 2, "settled pnl + rebate": 0, "pnl low": 0, "pnl high": 0}).to_string(index=False))


if __name__ == "__main__":                                    # python scripts/btc5m_quotes.py run|report [binance|coinbase|kraken]
    if len(sys.argv) > 2 and sys.argv[2] != "binance":        # the other feeds: the price that drives the guard comes from them, on the finer delays
        SOURCE, LATENCIES, OUT = sys.argv[2], (1, 2, 3, 4, 6), config.DATA / f"btc5m_quotes_{sys.argv[2]}.jsonl"
    {"run": run, "report": report}[sys.argv[1]]()
