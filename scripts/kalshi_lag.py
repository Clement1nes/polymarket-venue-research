"""After decisive news, how long do Kalshi's old prices keep filling? python scripts/kalshi_lag.py   (free: public APIs)

Each row of STORIES is a decisive Polymarket move already timed from its recorded book (data/news_lag.jsonl: t0 = the
first second its mid moved 5c within 10 s; settle_s = seconds until the winning side was at 95c) and the Kalshi
series that list the same story. For every Kalshi market of those series that the news decided (the side that won
was at 90c or less just before t0 and at 90c or more 15 minutes later), from Kalshi's public tape:

  k_move      when Kalshi's own price first traded 10c above its level before the news, relative to t0
              (negative: Kalshi moved before Polymarket's book did)
  taken@d     what takers who bought the winning side at 95c or less LATER than t0 + d paid and made after Kalshi's
              taker fee, at $1 a contract. Those offers stood until they were taken, so this is a lower bound on what
              a buyer arriving d seconds after Polymarket's move would have found.
  after_pm    the same, counted from the moment Polymarket itself was at 95c + 1 s: the strictest trigger there is,
              a price on another venue, no reading of news.

The winner is hindsight; the trigger times are not. Kalshi publishes no historical book, so nothing here is a fill
simulation.
"""
import sys

import numpy as np
import pandas as pd
import requests

from polybt import config, xlag

DELAYS = (1, 3, 5, 10, 20, 30, 60, 120)
STORIES = [  # (label, a unique piece of the Polymarket question in news_lag.jsonl or an epoch t0, settle_s if given by hand, Kalshi series)
    ("Jensen Huang resigns, 12 Nov", 1794491291, 49, ["KXCEONVDA", "KXBOARDJHUA"]),
    ("Jensen Huang reinstated, 23 Nov", 1795442152, 66, ["KXJOINJENSENHUANG"]),
    ("Guilfoyle asked to resign, 13 Oct", "Kimberly Guilfoyle out as U.S. Ambassador", None, ["KXGUILFOYLEOUT", "KXNEXTAMBGREECE", "KXUSAMBGREECE"]),
    ("Zacharia: Trump open to replacing her, 16 Oct", "Katie Zacharia out as Press Secretary", None, ["KXZACHARIAOUT", "KXHOWMANYPRESSSEC"]),
    ("Nobel Peace Prize, 9 Oct", "Navalnaya win the Nobel Peace Prize", None, ["KXNOBELPEACE"]),
    ("Bulgarian presidential election, 1 Nov", "Iliana Iotova win the next Bulgarian", None, ["KXBULGARIAPRES"]),
    ("Trump cabinet change, 6 Nov", "no one leave the Trump Cabinet", None, ["KXCABDEPART", "KXSMILLERANNOUNCEOUT"]),
    ("Next press secretary (Bartiromo), 17 Sep", "Maria Bartiromo be the next White House Press", None, ["KXNEXTPRESSECPERM"]),
    ("Next press secretary (Anna Kelly), 9 Oct", "Anna Kelly be the next White House Press", None, ["KXNEXTPRESSECPERM"]),
    ("Tarrant County Judge, 4 Nov", "Tarrant County Judge", None, ["KXTARRANTCOUNTYJUDGE"]),
    ("Israeli election seats, 27 Oct", "Likud win fewer than 20 seats", None, ["KXLIKUDCOUNT", "KXTOGETHERCOUNT", "KXYASHARCOUNT", "KXSHASCOUNT", "KXISRAELBLOCMAJ"]),
    ("Israeli election seats, 28 Oct", "Likud win 30-34 seats", None, ["KXLIKUDCOUNT", "KXTOGETHERCOUNT", "KXYASHARCOUNT", "KXSHASCOUNT", "KXISRAELBLOCMAJ"]),
    ("Anthropic IPO, 9 Nov", "Anthropic IPO by November 25", None, ["KXIPOANTHROPIC"]),
    ("Gemini release, 9 Nov", "Gemini Carbon released by November 11", None, ["KXGEMINI"]),
    ("Next James Bond, 20 Aug", "Theo James announced as next James Bond", None, ["KXBOND", "KXPERFORMROLE007"]),
    ("Florida governor called, 3 Nov", "Democrats win the Florida governor race", None, ["GOVPARTYFL", "KXGOVPARTYFL"]),
    ("Susie Wiles out, Aug-Oct", "Susie Wiles out as White House Chief of Staff", None, ["KXWILESOUT", "KXSMILLERANNOUNCEOUT", "KXNEXTCHIEFOFSTAFF"]),
]


def story_times() -> list:
    R = pd.DataFrame(config.read_jsonl(config.DATA / "news_lag.jsonl"))
    R = R[R.status == "ok"]
    out = []
    for label, key, settle, series in STORIES:
        if isinstance(key, int):
            out.append((label, key, settle, series))
            continue
        m = R[R.question.str.contains(key, regex=False)].sort_values("profit@0.5", ascending=False)
        if len(m):
            out.append((label, int(m.t0.iloc[0]), None if pd.isna(m.settle_s.iloc[0]) else float(m.settle_s.iloc[0]), series))
    return out


def markets(series: str, t0: int) -> list:
    """(ticker, 'yes' | 'no') for the series' resolved markets that were still open at t0."""
    out, cur = [], ""
    while True:
        r = requests.get(xlag.KALSHI + "/events", params={"series_ticker": series, "with_nested_markets": "true", "limit": 200, "cursor": cur}, timeout=60)
        if r.status_code != 200:
            return out
        j = r.json()
        for e in j.get("events", []):
            for m in e.get("markets") or []:
                if m.get("result") in ("yes", "no") and float(m.get("volume_fp") or 0) > 0 and pd.Timestamp(m["open_time"]).timestamp() < t0:
                    out.append((m["ticker"], m["result"]))
        cur = j.get("cursor") or ""
        if not cur:
            return out


def one(label, t0, settle, series) -> dict:
    rows, n_markets, k_moves, pre_prices = [], 0, [], []
    for s in series:
        for tk, res in markets(s, t0):
            k = xlag.kalshi_trades(tk, t0 - 1800, t0 + 1200)
            if k.empty:
                continue
            k["dt"] = k.ts - t0
            k["p"] = np.where(res == "yes", k.yes, 1 - k.yes)            # price of the side that won
            pre, post = k[k.dt < -5].p, k[(k.dt > 600)].p
            late = k[k.dt > 300].p
            if pre.empty or pre.iloc[-1] > .90 or late.empty or late.iloc[-1] < .90:
                continue                                                   # not decided by this news (or no trade to tell)
            n_markets += 1
            pre_prices.append(float(pre.iloc[-1]))
            moved = k[(k.dt > -1800) & (k.p >= pre.iloc[-1] + .10) & (k.dt > -300)]
            if len(moved):
                k_moves.append(float(moved.dt.iloc[0]))
            b = k[(k.taker_side == res) & (k.dt >= 0) & (k.p <= .95)]
            rows += [{"dt": r.dt, "n": r.n, "cost": r.n * r.p, "profit": r.n * (1 - r.p - xlag.KALSHI_FEE * r.p * (1 - r.p))} for r in b.itertuples()]
    X = pd.DataFrame(rows, columns=["dt", "n", "cost", "profit"])
    rec = {"story": label, "t0": pd.Timestamp(t0, unit="s").strftime("%m-%d %H:%M:%S"), "kalshi_markets": n_markets,
           "before": round(float(np.median(pre_prices)), 2) if pre_prices else None,
           "k_move_s": round(min(k_moves), 1) if k_moves else None, "pm_settle_s": settle}
    for d in DELAYS:
        rec[f"taken@{d}"] = round(X[X.dt >= d].profit.sum())
    rec["after_pm"] = round(X[X.dt >= settle + 1].profit.sum()) if settle is not None else None
    rec["after_pm_cost"] = round(X[X.dt >= settle + 1].cost.sum()) if settle is not None else None
    return rec


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    T = pd.DataFrame([one(*s) for s in story_times()])
    T.to_csv(config.DATA / "kalshi_lag.csv", index=False)
    print(T.to_string(index=False))
    ok = T[T.kalshi_markets > 0]
    print(f"\nstories with a Kalshi market the news decided: {len(ok)} of {len(T)}")
    print("Kalshi moved first (k_move < 0):", int((ok.k_move_s < 0).sum()), "| after Polymarket:", int((ok.k_move_s >= 0).sum()))
    print("total taken by later buyers:", {c: int(ok[c].sum()) for c in ok.columns if c.startswith("taken@")}, "| after Polymarket was at 95c:", int(ok.after_pm.fillna(0).sum()))
    sys.exit(0)
