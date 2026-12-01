"""Selling the word in mention markets before it is (not) said: python scripts/mention_fade.py run [min_event_usd] | report [min] [max]

"What will Trump say during his rally?" lists a market a word. Early in their life these markets show prices that
are too high: of 1,569 word markets in the 71 largest events, those shown at 35-65c six hours after they opened
resolved Yes 31-44% of the time. Shown prices are a midpoint (or 50c for an empty book), so this buys at the book:

  H hours after a word market was created (H = 2, 6, 24; 6 is the registered one), if it is still open, buy No with
  up to $200 from the recorded book (No is bought from the bids for Yes), only from bids for Yes between 20c and
  80c, 5% taker fee, held to resolution. The mirror trade, buying Yes from the offers in the same band, is the
  control: if both lose it is the spread, if No wins and Yes loses it is the bias.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from polybt import book, config, bookarchive

OUT = config.DATA / "mention_fade.jsonl"
HOURS, USD, FEE, LOW, HIGH = (2, 6, 24), 200.0, 0.05, 0.20, 0.80
S = book.SCALE


def buy(offers: list, usd: float = USD) -> tuple:
    """(shares, cost with fee) spending up to `usd` on offers [(price, size)] priced LOW to HIGH, cheapest first."""
    sh = cost = 0.0
    for q, s in sorted(offers):
        if not LOW - 1e-9 <= q <= HIGH + 1e-9:
            continue
        each = q + FEE * q * (1 - q)
        n = min(s, (usd - cost) / each)
        if n <= 1e-9:
            break
        sh, cost = sh + n, cost + n * each
    return sh, cost


def markets(min_usd: float, max_usd: float = float("inf")) -> pd.DataFrame:
    X = pd.read_json(config.DATA / "pm_mention_markets.json", dtype={"market_id": str, "event_id": str, "token_a": str})
    for c in ("created_at", "closed_at"):
        X[c] = pd.to_datetime(X[c], utc=True, format="mixed", errors="coerce")
    X = X[X.yes_won.notna() & X.created_at.notna() & X.closed_at.notna() & (X.closed_at >= pd.Timestamp("2026-05-28", tz="UTC"))]
    vol = X.groupby("event_id").volume.transform("sum")
    return X[(vol >= min_usd) & (vol < max_usd)].assign(event_usd=vol)


def run(min_usd: float = 50_000):
    X = markets(min_usd)
    done = {r["market_id"] for r in config.read_jsonl(OUT)}
    todo = [r for r in X.sample(frac=1, random_state=0).itertuples() if r.market_id not in done]    # a fixed random order: an interrupted run stays representative
    print("word markets", len(X), "in", X.event_id.nunique(), "events | to do", len(todo), flush=True)

    def files(r):
        a = int(r.created_at.timestamp())
        last = min(a + HOURS[-1] * 3600, int(r.closed_at.timestamp()) - 60)
        return bookarchive.l2_paths(r.token_a, (a + HOURS[0] * 3600 - 600) * 10**6, last * 10**6) if last > a + HOURS[0] * 3600 else []

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(3) as pool:      # the files download ahead of the reading
        for r, paths in zip(todo, pool.map(files, todo)):
            a, end = int(r.created_at.timestamp()), int(r.closed_at.timestamp())
            rec = {"market_id": r.market_id, "event_id": r.event_id, "event": r.event_title, "word": r.word, "yes": bool(r.yes_won), "event_usd": float(r.event_usd), "status": "no book", "at": {}}
            l2 = book.load_l2(paths) if paths else None
            if l2:
                rec["status"] = "ok"
                hours = [h for h in HOURS if a + h * 3600 < end - 60]
                for h, st in zip(hours, book.book_states(l2, [(a + h * 3600) * 10**6 for h in hours])):
                    if not st:
                        continue
                    bids, asks = [(q / S, s) for q, s in st[0]], [(q / S, s) for q, s in st[1]]
                    no, yes = buy([(1 - q, s) for q, s in bids]), buy(asks)
                    rec["at"][str(h)] = {"bid": bids[0][0] if bids else None, "ask": asks[0][0] if asks else None,
                                         "no_sh": no[0], "no_cost": no[1], "yes_sh": yes[0], "yes_cost": yes[1]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            x = rec["at"].get("6", {})
            print(f"{r.event_title[:46]:46s} {str(r.word)[:18]:18s} {rec['status']:8s} said {rec['yes']!s:5s} 6 h: bid {x.get('bid')} ask {x.get('ask')} No bought ${x.get('no_cost', 0):6.0f}", flush=True)


def report(min_usd: float = 50_000, max_usd: float = float("inf")):
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    R = R[(R.event_usd >= min_usd) & (R.event_usd < max_usd)]
    print(f"word markets {len(R)} in {R.event_id.nunique()} events of ${min_usd:,.0f} to ${max_usd:,.0f} | {R.status.value_counts().to_dict()} | said {R.yes.mean():.1%}")
    rows = []
    for h in map(str, HOURS):
        d = R[R["at"].map(lambda a: h in a)].copy()
        for side, wins in (("no", ~d.yes), ("yes", d.yes)):
            sh, cost = d["at"].map(lambda a: a[h][f"{side}_sh"]).to_numpy(), d["at"].map(lambda a: a[h][f"{side}_cost"]).to_numpy()
            pnl = np.where(wins, sh - cost, -cost)
            ev = pd.DataFrame({"e": d.event_id.to_numpy(), "pnl": pnl, "cost": cost}).groupby("e").sum()
            boot = [(lambda s: s.pnl.sum() / max(s.cost.sum(), 1))(ev.sample(len(ev), replace=True, random_state=i)) for i in range(2000)]
            t = cost > 0
            rows.append({"hours after creation": h, "bought": side.capitalize(), "open markets": len(d), "traded": int(t.sum()), "events": int((ev.cost > 0).sum()),
                         "avg price": cost[t].sum() / max(sh[t].sum(), 1), "won": float(np.asarray(wins)[t].mean()) if t.any() else 0, "spent": cost.sum(), "pnl": pnl.sum(),
                         "return": pnl.sum() / max(cost.sum(), 1), "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "events up": f"{int((ev.pnl > 0).sum())} / {int((ev.pnl < 0).sum())}"})
    print(f"\nup to ${USD:.0f} a market from bids or offers at {LOW:.0%} to {HIGH:.0%}, {FEE:.0%} fee, held to resolution:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    d = R[R["at"].map(lambda a: "6" in a)].copy()
    d["sh"], d["cost"], d["bid"] = d["at"].map(lambda a: a["6"]["no_sh"]), d["at"].map(lambda a: a["6"]["no_cost"]), d["at"].map(lambda a: a["6"]["bid"])
    d = d[d.cost > 0]
    d["pnl"] = np.where(~d.yes, d.sh - d.cost, -d.cost)
    d["band"] = pd.cut(d.bid, [0, .35, .5, .65, .8])
    print("\nNo bought 6 h after creation, by the best bid for Yes:")
    print(d.groupby("band", observed=True).agg(markets=("pnl", "size"), said=("yes", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).round(3).to_string())
    d["month"] = d.market_id.map(pd.read_json(config.DATA / "pm_mention_markets.json", dtype={"market_id": str}).set_index("market_id").created_at.astype(str).str[:7])
    print("\nby month the market opened:")
    print(d.groupby("month").agg(markets=("pnl", "size"), events=("event_id", "nunique"), said=("yes", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).round(3).to_string())
    d["who"] = d.event.str.extract(r"What will (.+?) say", expand=False).fillna("other").str.replace(r"^the ", "", regex=True)
    print("\nby speaker:")
    print(d.groupby("who").agg(markets=("pnl", "size"), events=("event_id", "nunique"), said=("yes", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).sort_values("spent", ascending=False).head(12).round(3).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*map(float, sys.argv[2:]))
