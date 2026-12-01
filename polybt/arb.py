"""Scan recorded order books for a guaranteed-payout arbitrage in events where exactly one outcome wins.

Polymarket's "neg-risk" events hold N Yes/No markets of which exactly one resolves Yes (a soccer match: home, draw,
away; a data release: one bracket). Two bundles then pay a fixed amount whatever happens:
  all_yes   one Yes share of every outcome pays $1.      Arbitrage if their asks, plus fees, sum to under $1.
  all_no    one No share of every outcome pays $(N-1).   Arbitrage if the Yes bids, minus fees, sum to over $1
            (a Yes bid at p is a No offer at 1-p: Polymarket shows one book from both sides).
Fees: taker fee rate * p * (1-p) per share on every leg. No exit: the bundle is held to resolution.

Seeing an arbitrage in a recording is not capturing it. Each episode is therefore also traded in simulation: the
orders are priced from the book at the first second it appears and reach the books `latency` seconds later (plus
the venue's hold on sports markets). A leg fills only if its price is still there, only for the size then at the
top of its book. Legs that fill beyond the smallest one are unhedged and are sold at the bid 60 s later, at a loss.

What this cannot see: an event whose outcomes are not truly exhaustive (every market resolves No: an abandoned
match, a result outside every bracket) pays an all_yes bundle nothing. Events flagged as having placeholder outcomes
are skipped, but the flag is Polymarket's, not a proof.
"""
import json

import numpy as np
import pandas as pd
import requests

from . import book, config, bookarchive

DIR = config.DATA / "arb"
LATENCIES_S = (0, 1, 3, 6)
MAX_USD = 500.0          # per bundle
UNWIND_S = 60


def event_legs(event_ids, max_legs: int = 8) -> pd.DataFrame:
    """Every market of each neg-risk event, straight from Gamma (the universe file drops low-volume markets, and a
    bundle missing one outcome is not a bundle). One row per leg; events that are augmented, not neg-risk, have a
    market without an order book, or have more than `max_legs` outcomes are left out."""
    DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DIR / "events.jsonl"
    cache = {}
    if cache_path.exists():
        cache = {e["id"]: e for e in map(json.loads, cache_path.read_text(encoding="utf-8").splitlines())}
    rows = []
    with open(cache_path, "a", encoding="utf-8") as out:
        for eid in map(str, event_ids):
            if eid not in cache:
                r = requests.get(f"https://gamma-api.polymarket.com/events/{eid}", timeout=60)
                if not r.ok:
                    continue
                cache[eid] = r.json()
                out.write(json.dumps(cache[eid]) + "\n")
            ev = cache[eid]
            ms = ev.get("markets") or []
            if not ev.get("negRisk") or ev.get("negRiskAugmented") or not 2 <= len(ms) <= max_legs \
                    or not all(m.get("negRisk") and m.get("enableOrderBook") and m.get("clobTokenIds") for m in ms):
                continue
            for m in ms:
                fee = m.get("feeSchedule") or {}
                rows.append({"event_id": eid, "title": ev.get("title"), "legs": len(ms), "market_id": m["id"],
                             "condition_id": m["conditionId"], "label": m.get("groupItemTitle") or m["question"],
                             "yes_token": json.loads(m["clobTokenIds"])[0],
                             "fee_rate": float(fee.get("rate", 0)) if m.get("feesEnabled") else 0.0,
                             "fee_type": m.get("feeType") or "none"})
    return pd.DataFrame(rows)


def tops(token: str, grid: np.ndarray):
    """Best ask, its size, best bid, its size at each grid second; NaN where there is no trustworthy book.
    None if the archive has no file for the token that day."""
    paths = bookarchive.l2_paths(token, int(grid[0]), int(grid[-1]))
    l2 = book.load_l2(paths) if paths else None
    if not l2:
        return None
    def top(bids, asks):  # only the best level of each side is kept, so a day of seconds stays small
        a, b = (min(asks) if asks else None), (max(bids) if bids else None)
        return (a / book.SCALE if a is not None else np.nan, asks[a] if a is not None else np.nan,
                b / book.SCALE if b is not None else np.nan, bids[b] if b is not None else np.nan)

    out = np.full((4, len(grid)), np.nan)
    for j, st in enumerate(book.book_states(l2, grid.tolist(), view=top)):
        if st:
            out[:, j] = st
    return out


def bundles(top: np.ndarray, fee_rate: np.ndarray) -> dict:
    """top: legs x 4 x seconds. For each bundle: per-leg price, size and exit bid, the fixed payoff, and the edge per
    bundle after fees at each second (NaN when any leg has no quote)."""
    ask, asz, bid, bsz = top[:, 0], top[:, 1], top[:, 2], top[:, 3]
    n = len(top)
    fee = lambda p: fee_rate[:, None] * p * (1 - p)
    no_px = 1 - bid
    return {"all_yes": {"px": ask, "size": asz, "exit": bid, "pay": 1.0, "edge": 1.0 - (ask + fee(ask)).sum(0)},
            "all_no": {"px": no_px, "size": bsz, "exit": 1 - ask, "pay": n - 1.0,
                       "edge": (n - 1.0) - (no_px + fee(no_px)).sum(0)}}


def episodes(b: dict, fee_rate: np.ndarray, delay_s: int = 0) -> list[dict]:
    """Each run of consecutive seconds with a positive edge, and what trading it would have made at each latency."""
    edge = np.nan_to_num(b["edge"], nan=-1.0)
    on = edge > 1e-9
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    out = []
    for s in starts:
        e = s
        while e + 1 < len(on) and on[e + 1]:
            e += 1
        limit = b["px"][:, s]
        q = min(np.nanmin(b["size"][:, s]), MAX_USD / limit.sum())
        rec = {"start": int(s), "seconds": int(e - s + 1), "edge": float(edge[s]), "max_edge": float(edge[s:e + 1].max()),
               "shares": float(q), "usd": float(q * limit.sum()), "paper_profit": float(q * edge[s])}
        for L in LATENCIES_S:
            j = s + L + delay_s
            if j + UNWIND_S >= edge.size:
                rec[f"pnl_{L}s"] = np.nan
                continue
            px, size = b["px"][:, j], np.nan_to_num(b["size"][:, j])
            fills = np.where(np.nan_to_num(px, nan=9.0) <= limit + 1e-9, np.minimum(q, size), 0.0)
            sets = fills.min()
            px = np.nan_to_num(px)
            cost = (fills * (px + fee_rate * px * (1 - px))).sum()
            ex = np.nan_to_num(b["exit"][:, j + UNWIND_S])  # no bid a minute later: the stray leg is written off
            unwind = ((fills - sets) * (ex - fee_rate * ex * (1 - ex))).sum()
            rec[f"pnl_{L}s"] = float(sets * b["pay"] + unwind - cost)
            rec[f"sets_{L}s"] = float(sets)
            rec[f"stray_{L}s"] = float((fills - sets).sum())
        out.append(rec)
    return out


def scan(legs: pd.DataFrame, day: str, delays: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan every event in `legs` for one UTC day. Returns (episodes, per-event coverage)."""
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    grid = np.arange(t0, t0 + 86400 * 10**6, 10**6)
    eps, cover = [], []
    for eid, g in legs.groupby("event_id", sort=False):
        top = [tops(tok, grid) for tok in g.yes_token]
        if any(t is None for t in top):
            cover.append({"event_id": eid, "title": g.title.iloc[0], "day": day, "legs": len(g), "status": "missing a leg's book"})
            continue
        top, rate = np.stack(top), g.fee_rate.to_numpy(float)
        delay = int(np.ceil(max((delays or {}).get(c, 0) for c in g.condition_id)))
        quoted = {}
        for name, b in bundles(top, rate).items():
            quoted[name] = int(np.isfinite(b["edge"]).sum())
            for ep in episodes(b, rate, delay):
                eps.append({"event_id": eid, "title": g.title.iloc[0], "day": day, "legs": len(g), "fee_type": g.fee_type.iloc[0],
                            "bundle": name, "t": pd.Timestamp(int(grid[ep["start"]]), unit="us", tz="UTC"), "delay_s": delay, **ep})
        cover.append({"event_id": eid, "title": g.title.iloc[0], "day": day, "legs": len(g), "status": "scanned",
                      "fee_type": g.fee_type.iloc[0], "seconds_all_yes": quoted["all_yes"], "seconds_all_no": quoted["all_no"]})
    return pd.DataFrame(eps), pd.DataFrame(cover)


def report(eps: pd.DataFrame, cover: pd.DataFrame, name: str, note: str = "") -> str:
    fmt = lambda d: "```\n" + d.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    done = cover[cover.status == "scanned"]
    out = [f"# Guaranteed-payout arbitrage scan: {name}\n", note,
           f"\n{len(done)} event-days scanned second by second ({int(done.seconds_all_yes.sum()):,} quoted seconds), "
           f"{int((cover.status != 'scanned').sum())} skipped for a missing book. Bundles capped at ${MAX_USD:,.0f}. "
           "An episode is a run of consecutive seconds in which a bundle costs less than it pays, after fees.\n"]
    if not len(eps):
        out.append("**No episode found.**\n")
    else:
        g = eps.groupby(["fee_type", "bundle"])
        summ = pd.DataFrame({"episodes": g.size(), "events": g.event_id.nunique(), "median_seconds": g.seconds.median(),
                             "one_second_only": g.seconds.apply(lambda s: (s == 1).mean()), "median_edge": g.edge.median(),
                             "median_usd": g.usd.median(), "paper_profit": g.paper_profit.sum(),
                             **{f"pnl_{L}s": g[f"pnl_{L}s"].sum() for L in LATENCIES_S}}).reset_index()
        out += ["## Episodes and what trading them would have made\n",
                "`paper_profit`: filled instantly at the prices seen. `pnl_Ls`: orders arrive L seconds after the first "
                "second of the episode (plus the market's own hold), legs that miss are unwound at a loss.\n", fmt(summ),
                "## Largest episodes by paper profit\n",
                fmt(eps.sort_values("paper_profit", ascending=False).head(15).assign(
                    title=lambda d: d.title.str[:38], t=lambda d: d.t.dt.strftime("%m-%d %H:%M:%S"))[
                    ["t", "title", "bundle", "legs", "seconds", "edge", "usd", "paper_profit"] + [f"pnl_{L}s" for L in LATENCIES_S]])]
        completed = pd.DataFrame({f"{L}s": [(eps[f"sets_{L}s"] > 0).mean(), (eps[f"stray_{L}s"] > 0).mean(),
                                            eps[f"pnl_{L}s"].sum(), eps[f"pnl_{L}s"].mean()] for L in LATENCIES_S},
                                 index=["got a full bundle", "left with a stray leg", "total P&L", "P&L per episode"]).reset_index()
        out += ["## By latency, all episodes\n", fmt(completed)]
    path = config.ROOT / "reports" / f"arb_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    eps.to_parquet(config.DATA / f"arb_{name}.parquet")
    cover.to_parquet(config.DATA / f"arb_cover_{name}.parquet")
    return str(path)


# ---- the same idea across the LINES of one game ------------------------------------------------------------------
# "Over 2.5" can never be less likely than "Over 3.5", so Over 2.5 + Under 3.5 pays at least $1 whatever the score
# (and $2 if the total lands between the lines). The same holds for two spreads on one team. A pair of asks that
# sums to under $1 after fees is therefore an arbitrage across two markets of one game.

def ladder_bundle(top: np.ndarray, fee_rate: np.ndarray, lo: int, hi: int) -> tuple[dict, np.ndarray]:
    """top: lines x 4 x seconds for each line's FIRST token (Over, or the named team covering), rows sorted from the
    easiest line to the hardest. Buys the first token of line `lo` and the second token of line `hi` (a bid on the
    first token at p is an offer of the second at 1-p). Returns the bundle and the two legs' fee rates."""
    rate = fee_rate[[lo, hi]]
    px = np.stack([top[lo, 0], 1 - top[hi, 2]])
    return {"px": px, "size": np.stack([top[lo, 1], top[hi, 3]]), "exit": np.stack([top[lo, 2], 1 - top[hi, 0]]),
            "pay": 1.0, "edge": 1.0 - (px + rate[:, None] * px * (1 - px)).sum(0)}, rate


def scan_ladders(groups, hold_s=(1, 3)) -> pd.DataFrame:
    """groups: iterable of (key, start, frame) where frame has token_a, fee_rate, x sorted by x (token_a wins when
    the total or margin exceeds x) and start is the game's kick-off. Scans every pair of lines second by second from
    an hour before kick-off to five hours after. Each group's result is written as soon as it is known."""
    DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DIR / "ladders.jsonl"
    done = {r["group"]: r for r in config.read_jsonl(cache_path) if "group" in r}
    with config.open_jsonl(cache_path) as out:
        for key, start, g in groups:
            if key in done:
                continue
            t0 = int((start - pd.Timedelta(hours=1)).value // 1000)
            grid = np.arange(t0, t0 + 6 * 3600 * 10**6, 10**6)
            top = [tops(tok, grid) for tok in g.token_a]
            keep = [i for i, t in enumerate(top) if t is not None]
            rec = {"group": key, "lines": len(g), "lines_with_book": len(keep), "pairs": 0, "quoted_pair_seconds": 0, "episodes": []}
            if len(keep) >= 2:
                top, rate, x = np.stack([top[i] for i in keep]), g.fee_rate.to_numpy(float)[keep], g.x.to_numpy(float)[keep]
                for lo in range(len(keep)):
                    for hi in range(lo + 1, len(keep)):
                        b, r2 = ladder_bundle(top, rate, lo, hi)
                        rec["pairs"] += 1
                        rec["quoted_pair_seconds"] += int(np.isfinite(b["edge"]).sum())
                        # the venue holds marketable sports orders 1-3 s: traded at both ends of that range
                        for fast, slow in zip(episodes(b, r2, hold_s[0]), episodes(b, r2, hold_s[1])):
                            rec["episodes"].append({"x_lo": x[lo], "x_hi": x[hi], "t": int(grid[fast["start"]]), **fast,
                                                    **{f"slow_{k}": v for k, v in slow.items() if k.startswith("pnl_")}})
            out.write(json.dumps(rec) + "\n")
            out.flush()
            done[key] = rec
    return pd.DataFrame(done.values())
