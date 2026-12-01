"""Buying the favourite a few days before a market's scheduled end: python scripts/favourites.py prices|run|report NAME

Long shots are sold dear on Polymarket (takers who pay under 10c lose three quarters of it, `scripts/taker_map.py`),
and the other side of a long shot is a favourite: if Yes at 5c is too dear, No at 95c is too cheap. Displayed prices
say so (favourites shown at 90-97c won about 97.5%, at 80-90c about 90%); this buys at the book.

NAME is a market list built with no volume floor (data/other_all_<NAME>.parquet, `confirm.all_settled_tagged`):
every non-sports, non-crypto market by its SCHEDULED end date. Temperature markets are left out (tested, no edge).

  prices   the displayed price DAYS (3) days before the scheduled end, to find the markets worth a book read.
  run      at that moment, from the recorded book: the side whose best offer is between 80c and 97c, if its bid is
           within 3c of the offer: buy up to $100 at offers of 97c or less, 5% taker fee, hold to settlement
           (whenever that is; a market that closed before the moment is not traded). Also read 1 and 7 days before.
  report   return on money spent, 95% interval resampling END DAYS (markets that end together move together).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from polybt import book, config, bookarchive

DAYS, ALSO, USD, LOW, HIGH, SPREAD, FEE = 3, (1, 7), 100.0, 0.80, 0.97, 0.03, 0.05
S = book.SCALE


def markets(name: str) -> pd.DataFrame:
    d = pd.read_parquet(config.DATA / f"other_all_{name}.parquet").drop_duplicates("market_id")
    d = d[~d.question.str.contains("temperature|Up or Down", na=False) & (d.kind != "weather_fees") & ((d.final >= .97) | (d.final <= .03))].copy()
    d["end"] = pd.to_datetime(d.end_date, utc=True, errors="coerce")
    d["created_at"], d["closed_at"] = pd.to_datetime(d.created_at, utc=True, format="mixed"), pd.to_datetime(d.closed_at, utc=True, format="mixed")
    d = d.dropna(subset=["end"])
    return d[d.end - d.created_at >= pd.Timedelta(days=DAYS, hours=6)]              # it existed at the moment


def side(state):
    """(is Yes, offers [(price, size)] cheapest first, best bid of that side) for the side whose best offer is LOW to HIGH."""
    if not state or not state[0] or not state[1]:
        return None
    bids, asks = [(q / S, s) for q, s in state[0]], [(q / S, s) for q, s in state[1]]
    for yes, offers, bid in ((True, asks, bids[0][0]), (False, [(1 - q, s) for q, s in bids], 1 - asks[0][0])):
        if LOW - 1e-9 <= offers[0][0] <= HIGH + 1e-9:
            return yes, offers, bid
    return None


def buy(offers: list) -> tuple:
    """(shares, cost, fee) for up to USD at offers of HIGH or less."""
    sh = cost = fee = 0.0
    for q, s in offers:
        if q > HIGH + 1e-9 or USD - cost < 1e-9:
            break
        n = min(s, (USD - cost) / q)
        sh, cost, fee = sh + n, cost + n * q, fee + FEE * n * q * (1 - q)
    return sh, cost, fee


def prices(name: str):
    M = markets(name)
    out_path = config.DATA / f"favourites_prices_{name}.jsonl"
    have = {r["market_id"] for r in config.read_jsonl(out_path)}
    sess = requests.Session()

    def one(r):
        t = int(r.end.timestamp()) - DAYS * 86400
        try:
            j = sess.get("https://clob.polymarket.com/prices-history", params={"market": r.token_a, "startTs": t - 12 * 3600, "endTs": t, "fidelity": 60}, timeout=60).json()
        except Exception:
            return None
        h = [x["p"] for x in j.get("history", []) if t - 12 * 3600 <= x["t"] <= t]
        return {"market_id": str(r.market_id), "p": h[-1] if h else None}

    todo = [r for r in M.itertuples() if str(r.market_id) not in have]
    print("markets with a scheduled end", len(M), "| to do", len(todo), flush=True)
    with config.open_jsonl(out_path) as f, ThreadPoolExecutor(6) as pool:
        for rec in pool.map(one, todo):
            if rec:
                f.write(json.dumps(rec) + "\n")
    P = pd.DataFrame(config.read_jsonl(out_path)).dropna()
    fav = np.maximum(P.p, 1 - P.p)
    print("priced", len(P), "| favourite shown at 78c to 98c:", int(((fav >= LOW - .02) & (fav <= HIGH + .01)).sum()))


def run(name: str):
    M = markets(name)
    P = pd.DataFrame(config.read_jsonl(config.DATA / f"favourites_prices_{name}.jsonl")).dropna()
    fav = np.maximum(P.p, 1 - P.p)
    M = M[M.market_id.astype(str).isin(set(P.market_id[(fav >= LOW - .02) & (fav <= HIGH + .01)]))]
    out_path = config.DATA / f"favourites_{name}.jsonl"
    done = {r["market_id"] for r in config.read_jsonl(out_path)}
    todo = [r for r in M.sample(frac=1, random_state=0).itertuples() if str(r.market_id) not in done]
    print("candidates", len(M), "| to do", len(todo), flush=True)
    moments = lambda r: {d: int(r.end.timestamp()) - d * 86400 for d in (DAYS, *ALSO) if r.created_at.timestamp() < r.end.timestamp() - d * 86400 - 3600}   # noqa: E731

    def files(r):
        return {d: bookarchive.l2_paths(r.token_a, (t - 300) * 10**6, t * 10**6) for d, t in moments(r).items()}

    with config.open_jsonl(out_path) as out, ThreadPoolExecutor(3) as pool:
        for r, paths in zip(todo, pool.map(files, todo)):
            rec = {"market_id": str(r.market_id), "event_id": r.event_id, "question": r.question, "kind": r.kind, "yes_won": bool(r.final >= .97), "end": int(r.end.timestamp()),
                   "closed": int(r.closed_at.timestamp()), "at": {}}
            for d, t in moments(r).items():
                l2 = book.load_l2(paths[d]) if paths[d] and t < rec["closed"] else None
                x = side(book.book_states(l2, [t * 10**6])[0]) if l2 else None
                if x and x[1][0][0] - x[2] <= SPREAD + 1e-9:
                    sh, cost, fee = buy(x[1])
                    rec["at"][str(d)] = {"yes": x[0], "ask": x[1][0][0], "bid": x[2], "shares": sh, "cost": cost, "fee": fee, "won": bool(x[0] == rec["yes_won"])}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            a = rec["at"].get(str(DAYS))
            if a:
                print(f"{r.question[:70]:70s} {'Yes' if a['yes'] else 'No ':3s} at {a['ask']:.3f} won {a['won']}", flush=True)


def report(name: str):
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    R = pd.DataFrame(config.read_jsonl(config.DATA / f"favourites_{name}.jsonl"))
    print(f"{name}: candidates read {len(R)}")

    def frame(d):
        X = R[R["at"].map(lambda a: str(d) in a)]
        T = pd.DataFrame(X["at"].map(lambda a: a[str(d)]).tolist(), index=X.index).join(X[["event_id", "question", "kind", "end", "closed"]])
        T["pnl"], T["day"], T["held"] = T.shares * T.won - T.cost - T.fee, T.end // 86400, (T.closed - (T.end - d * 86400)) / 86400
        return T

    def line(T, label):
        g = T.groupby("day")[["pnl", "cost"]].sum()
        boot = [(lambda b: b.pnl.sum() / b.cost.sum())(g.sample(len(g), replace=True, random_state=i)) for i in range(2000)] if len(g) > 1 else [0]
        return {"": label, "markets": len(T), "events": T.event_id.nunique(), "end days": len(g), "avg offer": T.cost.sum() / max(T.shares.sum(), 1), "won": T.won.mean(), "spent": T.cost.sum(), "pnl": T.pnl.sum(),
                "return": T.pnl.sum() / max(T.cost.sum(), 1), "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "days up": float((g.pnl > 0).mean()), "median days held": T.held.median()}

    rows = []
    for d in (DAYS, *ALSO):
        T = frame(d)
        rows += [line(T, f"{d} d before the end: offers 80-97c"), line(T[T.ask < .90], f"{d} d: 80-90c"), line(T[T.ask >= .90], f"{d} d: 90-97c")]
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    T = frame(DAYS)
    print(f"\n{DAYS} d before, by fee type:")
    print(pd.DataFrame([line(g, k) for k, g in T.groupby("kind")]).round(4)[["", "markets", "end days", "won", "spent", "pnl", "return", "95% low", "95% high"]].to_string(index=False))
    T["week"] = pd.to_datetime(T.end, unit="s").dt.strftime("%G-w%V")
    print("\nby week of the end date:")
    print(T.groupby("week").agg(markets=("pnl", "size"), won=("won", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).round(3).to_string())
    T["elec"] = T.question.str.contains("House seat|Senate|governor|Governor|Midterm|Balance of Power|presidential|election|Election|win the most|First Round", regex=True)
    print("\nelection questions and the rest:")
    print(pd.DataFrame([line(g, "election" if k else "not election") for k, g in T.groupby("elec")]).round(4)[["", "markets", "end days", "won", "spent", "pnl", "return", "95% low", "95% high"]].to_string(index=False))
    print("\nthe losses:")
    print(T[~T.won].assign(q=T.question.str[:76]).sort_values("pnl")[["q", "yes", "ask", "pnl"]].head(25).round(3).to_string(index=False))


if __name__ == "__main__":
    {"prices": prices, "run": run, "report": report}[sys.argv[1]](sys.argv[2])
