"""What Polymarket's daily liquidity rewards would have paid a small resting quote.

The maker backtest (maker.py) counts trading P&L and the fee rebate, not the liquidity rewards: a daily pool per
market shared among resting orders within `max_spread` of the midpoint, each scored ((v - s) / v)^2 * size
(docs.polymarket.com/market-makers/liquidity-rewards, read 2026-11-17). This estimates the share of a quote of
QUOTE_USD a side at the best bid and offer, the same quote maker.py trades.

The recorded book does not say who owns which order, so the competitors' total is taken as the smaller side of the
whole book. The true total (each maker's own smaller side, summed) is lower, so our share is understated; the
`share_hi` column instead takes a third of the larger side, the least the rules can give the rest of the book when
single-sided orders score, and overstates it. The plain midpoint is used (the docs do not define the adjusted one).
The reward settings are today's, read from Gamma: past settings are not published.
"""
import numpy as np

from . import book, config, maker, bookarchive

SINGLE_SIDED_C = 3.0


def share_view(max_spread_c: float, min_size: float, quote_usd: float = maker.QUOTE_USD, deep: tuple | None = None):
    """A view for book.book_states: (our share low, our share high, midpoint) at one moment, NaN where nothing scores.
    `deep=(fraction, shares)`: instead of joining the best prices, rest `shares` a side at `fraction` of the max
    spread away from the midpoint."""
    v = max_spread_c / 100

    def view(bids, asks):
        if not bids or not asks:
            return np.nan, np.nan, np.nan
        bb, ba = max(bids) / book.SCALE, min(asks) / book.SCALE
        mid = (bb + ba) / 2
        score = lambda p, size: ((v - abs(p - mid)) / v) ** 2 * size if abs(p - mid) < v and size >= min_size else 0.0
        q1 = sum(score(p / book.SCALE, s) for p, s in bids.items())
        q2 = sum(score(p / book.SCALE, s) for p, s in asks.items())
        if deep:
            ours = score(mid - deep[0] * v, deep[1])       # both sides sit equally far out
        else:
            size = max(quote_usd / mid, 5.0)
            ours = min(score(bb, size), score(ba, size))
        if ours <= 0:
            return 0.0, 0.0, mid
        two_sided_only = mid < .10 or mid > .90
        lo_rest = min(q1, q2) if two_sided_only else max(min(q1, q2), max(q1, q2) / SINGLE_SIDED_C)
        hi_rest = min(q1, q2) if two_sided_only else max(q1, q2) / SINGLE_SIDED_C
        return ours / (ours + lo_rest), ours / (ours + hi_rest), mid
    return view


def day_share(token: str, day: str, max_spread_c: float, min_size: float, samples: int = 96, deep: tuple | None = None):
    """Mean share over `samples` evenly spaced moments of one UTC day; None if there is no book file."""
    import pandas as pd
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    grid = (t0 + (np.arange(samples) + .5) * 86400e6 / samples).astype(np.int64)
    paths = bookarchive.l2_paths(token, int(grid[0]), int(grid[-1]))
    l2 = book.load_l2(paths) if paths else None
    if not l2:
        return None
    st = [s for s in book.book_states(l2, grid.tolist(), view=share_view(max_spread_c, min_size, deep=deep)) if s]
    if not st:
        return None
    lo, hi, mid = np.array(st).T
    return {"share_lo": float(np.nanmean(lo)), "share_hi": float(np.nanmean(hi)), "mid": float(np.nanmean(mid)),
            "scoring": float(np.mean(lo > 0)), "samples": len(st)}


def deep_quote_day(top: np.ndarray, grid: np.ndarray, trades, offset: float, shares: float, cap_quotes: int = maker.CAP_QUOTES,
                   fee_rate: float = 0.0) -> dict:
    """Trading result of resting `shares` a side `offset` away from the midpoint, re-priced once a second.

    A quote that far out is reached only when a trade prints at or through its price before the next re-pricing; it
    is then filled in full (no queue is assumed ahead: out there, more fills is the cautious assumption, because a
    fill means the market has just jumped past us). One fill a side a second. The position is capped at
    `cap_quotes` quotes and valued at the end of the day at the mid and as dumped into the book with the taker fee."""
    ask, bid = top[0], top[2]
    mid = (ask + bid) / 2
    j = np.searchsorted(grid, trades.ts.to_numpy(), side="left") - 1     # the second whose quote the trade meets
    px, side = trades.price.to_numpy(), trades.side.to_numpy()
    ok = (j >= 0) & (j < len(grid))
    m = np.where(ok, mid[np.clip(j, 0, len(grid) - 1)], np.nan)
    hit_bid = ok & (side < 0) & (px <= m - offset + 1e-9)                # a taker sell at or below our bid
    hit_ask = ok & (side > 0) & (px >= m + offset - 1e-9)
    pos = cash = 0.0
    fills, last = 0, {+1: -1, -1: -1}
    for k in np.flatnonzero(hit_bid | hit_ask):
        ours = +1 if hit_bid[k] else -1
        if last[ours] == j[k] or ours * pos >= cap_quotes * shares - 1e-9:
            continue
        last[ours] = j[k]
        pos += ours * shares
        cash -= ours * shares * (m[k] - ours * offset)
        fills += 1
    live = np.flatnonzero(np.isfinite(mid))
    if not len(live):
        return {"fills": 0, "pos": 0.0, "pnl_mid": 0.0, "pnl_dumped": 0.0}
    e = live[-1]
    exit_px = bid[e] if pos > 0 else ask[e]
    dump = pos * exit_px - abs(pos) * fee_rate * exit_px * (1 - exit_px) if pos else 0.0
    return {"fills": fills, "pos": pos, "pnl_mid": cash + pos * mid[e], "pnl_dumped": cash + dump}


FRACS, SHARES = (0.25, 0.5, 0.75), 200.0     # how far out to rest (share of the max spread; 0.5 is the one to read) and how much


def settings(market_ids) -> "pd.DataFrame":
    """Today's reward settings of each market, from Gamma: daily pool (USD), max spread (cents), min size (shares)."""
    import pandas as pd
    import requests
    rows = []
    for i in market_ids:
        r = requests.get(f"https://gamma-api.polymarket.com/markets/{i}", timeout=30)
        if r.ok:
            m = r.json()
            rows.append({"market_id": str(i), "q": m["question"][:45], "min_size": m.get("rewardsMinSize"), "max_spread": m.get("rewardsMaxSpread"),
                         "daily": sum(float(c.get("rewardsDailyRate") or 0) for c in m.get("clobRewards") or [])})
    return pd.DataFrame(rows)


def run(rw, universe, days: list[str]) -> "pd.DataFrame":
    """Deep quotes on every rewarded market in `rw` for each day: trading result and reward estimate per market-day.
    Resumable (data/rewards_deep.jsonl)."""
    import json
    import pandas as pd
    from . import arb
    u = universe.set_index("market_id")
    path = config.DATA / "rewards_deep.jsonl"
    done = {(r["market_id"], r["day"]) for r in config.read_jsonl(path)}
    with config.open_jsonl(path) as out:
        for day in days:
            t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
            grid = np.arange(t0, t0 + 86400 * 10**6, 10**6)
            samp = grid[450::900]                                   # 96 moments a day for the reward share
            for m in rw[rw.daily > 0].itertuples():
                if (m.market_id, day) in done:
                    continue
                tok = u.loc[m.market_id]
                top = arb.tops(tok.token_a, grid)
                rec = {"market_id": m.market_id, "day": day, "q": m.q, "daily": m.daily, "max_spread": m.max_spread, "status": "no book"}
                if top is not None:
                    tp = maker.tape(tok.token_a, tok.token_b, day)
                    l2 = book.load_l2(bookarchive.l2_paths(tok.token_a, int(grid[0]), int(grid[-1])))
                    views = [share_view(m.max_spread, m.min_size, deep=(f, SHARES)) for f in FRACS]
                    st = [x for x in book.book_states(l2, samp.tolist(), view=lambda b, a: [v(b, a) for v in views]) if x]
                    rec.update(status="ok", mid=float(np.nanmean((top[0] + top[2]) / 2)), trades=len(tp))
                    for i, f in enumerate(FRACS):
                        r = deep_quote_day(top, grid, tp, f * m.max_spread / 100, SHARES, fee_rate=float(tok.fee_rate))
                        sh = np.array([x[i][:2] for x in st]) if st else np.zeros((1, 2))
                        rec.update({f"fills_{f}": r["fills"], f"pos_{f}": r["pos"], f"pnl_mid_{f}": r["pnl_mid"], f"pnl_dumped_{f}": r["pnl_dumped"],
                                    f"reward_lo_{f}": m.daily * float(np.nanmean(sh[:, 0])), f"reward_hi_{f}": m.daily * float(np.nanmean(sh[:, 1]))})
                out.write(json.dumps(rec) + "\n")
                out.flush()
    d = pd.DataFrame(config.read_jsonl(path)).drop_duplicates(["market_id", "day"])
    return d[d.status == "ok"]
