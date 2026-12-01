"""What did resting orders make in the 5-minute Bitcoin markets? python scripts/btc5m_makers.py run|report   (free: public tape)

Every fill of every "Bitcoin Up or Down" 5-minute market in `data/hft_markets.jsonl` that has closed, from the side of
the order that was resting: it sold what the taker bought (or bought what the taker sold) and holds it to
settlement. No model and no simulated fill: this is what all makers together were filled on.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from polybt import config, wallets

DIR, FEE, REBATE = config.DATA / "hft_btc5m", 0.05, 0.20


def maker(side, price, size, won) -> tuple:
    """(profit, money put up) of the resting order behind one taker fill of an outcome that paid `won` (1 or 0) a share."""
    sold = side == "BUY"                                       # the taker bought, so the resting order sold
    return np.where(sold, size * (price - won), size * (won - price)), np.where(sold, size * (1 - price), size * price)


def one(m: dict):
    path = DIR / f"{m['id']}.parquet"
    if path.exists():
        return
    g = requests.get(f"https://gamma-api.polymarket.com/markets/{m['id']}", timeout=60).json()
    paid = [float(x) for x in json.loads(g.get("outcomePrices") or "[]")]
    if sorted(paid) != [0.0, 1.0]:
        return print("not settled:", m["question"], flush=True)
    rows = [(t["timestamp"], t["side"], t["outcome_index"], t["size"], t["price"], t["proxy_wallet"]) for t in wallets.event_trades([str(m["event"])]) if t["condition_id"] == m["condition"]]
    f = pd.DataFrame(rows, columns=["t", "side", "outcome", "size", "price", "wallet"])
    f["won"] = f.outcome.map(lambda i: paid[i])
    f["end"] = int(pd.Timestamp(g["endDate"]).timestamp())
    f.to_parquet(path)
    print(f"{m['question'][20:]:36s} fills {len(f):6,}", flush=True)


def run():
    DIR.mkdir(exist_ok=True)
    M = [m for m in config.read_jsonl(config.DATA / "hft_markets.jsonl") if m["kind"] == "crypto up/down 5m" and m["slug"].startswith("btc-") and m["closed"]]
    print("markets", len(M), flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, M))


def table(f: pd.DataFrame, by) -> pd.DataFrame:
    g = f.groupby(by, observed=True).agg(fills=("pnl", "size"), put_up=("put", "sum"), pnl=("pnl", "sum"), rebate=("rebate", "sum"))
    return g.assign(before_rebate=g.pnl / g.put_up, after_rebate=(g.pnl + g.rebate) / g.put_up).round({"put_up": 0, "pnl": 0, "rebate": 0, "before_rebate": 4, "after_rebate": 4})


def report():
    pd.set_option("display.width", 220)
    f = pd.concat([pd.read_parquet(p).assign(market=p.stem) for p in sorted(DIR.glob("*.parquet"))], ignore_index=True)
    f["pnl"], f["put"] = maker(f.side, f.price, f["size"], f.won)
    f["rebate"] = REBATE * FEE * f.price * (1 - f.price) * f["size"]
    f["usd"], f["left"] = f["size"] * f.price, f.end - f.t
    live = f[f.left >= 0]                                      # fills after the window closed are redemptions at 99c+, not trading
    mk = live.groupby("market")[["pnl", "put", "rebate"]].sum()
    boot = np.array([[s.pnl.sum() / s.put.sum(), (s.pnl.sum() + s.rebate.sum()) / s.put.sum()] for s in (mk.sample(len(mk), replace=True, random_state=i) for i in range(2000))])
    print(f"markets {f.market.nunique()} | fills {len(live):,} | takers paid ${live.usd.sum():,.0f} | resting orders put up ${live.put.sum():,.0f}")
    print(f"resting side: {mk.pnl.sum() / mk.put.sum():+.2%} before the rebate (95% {np.percentile(boot[:, 0], 2.5):+.2%} to {np.percentile(boot[:, 0], 97.5):+.2%}), "
          f"{(mk.pnl.sum() + mk.rebate.sum()) / mk.put.sum():+.2%} after (95% {np.percentile(boot[:, 1], 2.5):+.2%} to {np.percentile(boot[:, 1], 97.5):+.2%}) | "
          f"pnl ${mk.pnl.sum():,.0f}, rebate ${mk.rebate.sum():,.0f}, taker fees ${mk.rebate.sum() / REBATE:,.0f} | markets where it was up {(mk.pnl + mk.rebate > 0).mean():.0%}")
    n = live.groupby("wallet").usd.transform("size")
    for title, by in (("by seconds left in the window", pd.cut(live.left, [-1, 10, 30, 60, 120, 300, 10**9], labels=["0-10", "10-30", "30-60", "60-120", "120-300", "before it opens"])),
                      ("by price of the fill", pd.cut(live.price, [0, .1, .3, .7, .9, 1], labels=["under 10c", "10-30c", "30-70c", "70-90c", "90c+"])),
                      ("by size of the fill", pd.cut(live.usd, [0, 5, 50, 500, 10**9], labels=["under $5", "$5-50", "$50-500", "$500+"])),
                      ("by how many fills the taking wallet made that day", pd.cut(n, [0, 10, 100, 1000, 10**9], labels=["1-10", "11-100", "101-1,000", "over 1,000"]))):
        print(f"\n{title}:")
        print(table(live.assign(k=by), "k").to_string())
    w = live.assign(taker=-live.pnl - live.rebate / REBATE).groupby("wallet").agg(fills=("usd", "size"), paid=("usd", "sum"), made=("taker", "sum"))
    print(f"\ntaking wallets {len(w):,} | the 10 that paid most (profit after their fee):")
    print(w.nlargest(10, "paid").round(0).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
