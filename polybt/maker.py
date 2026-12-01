"""Backtest of a small, passive market maker with a position cap, on recorded books and the recorded trade tape.

The strategy, once a second, per market:
  rest a buy order at the best bid and a sell order at the best offer (joining the price, never improving it),
  each for QUOTE_USD; stop buying once long CAP_QUOTES quotes, stop selling once short that many.
It never takes liquidity while running. At the end of the day it is flat-valued two ways: at the mid, and as if
it dumped its position into the book and paid the taker fee.

Fills are the hard part of any maker backtest, and every assumption here leans against the strategy:
  - a new order joins the BACK of the queue: everything displayed at that price when it is placed is ahead of it;
  - the queue ahead shrinks only when trades print at that price. Cancellations are assumed to come from behind
    us, so they never move us forward;
  - a trade printing through our price (below our bid, above our offer) fills us in full, at our price: when the
    market runs over a quote, the quote is hit;
  - orders are re-priced only once a second, so trades inside the second hit the stale quote.
What is NOT modelled: that our own size would be visible to others, and that a real order takes tens of
milliseconds to place or cancel. A trade on the No token at p is a trade on the Yes book at 1-p (each match is
reported once, on the taker's token; checked 2026-11-17), so both tapes are merged into the Yes book.

Makers pay no fee. The maker rebate is taken as rebate_rate * the taker fee on our filled volume, reported apart.
"""
import numpy as np
import pandas as pd

from . import arb, config, bookarchive

QUOTE_USD = 100.0
CAP_QUOTES = 3
EPS = 1e-9


def tape(yes_token: str, no_token: str, day: str) -> pd.DataFrame:
    """Every trade of the market that day as a trade on the Yes book: ts (us), side (+1 taker bought Yes), price, shares."""
    parts = []
    for token, flip in ((yes_token, False), (no_token, True)):
        path = bookarchive.fetch("trades", day, token)
        if path is None:
            continue
        try:
            t = pd.read_csv(path, usecols=["timestamp", "side", "price", "amount"])
        except pd.errors.EmptyDataError:
            continue
        side = np.where(t.side == "buy", 1, -1)
        parts.append(pd.DataFrame({"ts": t.timestamp, "side": -side if flip else side,
                                   "price": 1 - t.price if flip else t.price, "shares": t.amount}))
    if not parts:
        return pd.DataFrame(columns=["ts", "side", "price", "shares"])
    return pd.concat(parts).sort_values("ts", kind="stable").reset_index(drop=True)


def simulate(top: np.ndarray, grid: np.ndarray, trades: pd.DataFrame, fee_rate: float, rebate_rate: float,
             sides=(+1, -1), cap_quotes: int = CAP_QUOTES) -> dict:
    """One market-day. top: 4 x seconds (ask, ask size, bid, bid size). Returns the day's totals.
    `sides`: +1 rests buy orders, -1 sell orders. `cap_quotes`: how many quotes the position may reach."""
    ask, asz, bid, bsz = top
    pos = cash = rebate = volume = 0.0
    fills = 0
    max_pos_usd = 0.0
    quote = {+1: None, -1: None}   # +1: our buy order (hit by taker sells), -1: our sell order. [price, queue ahead, size]
    tts, tside, tpx, tsh = trades.ts.to_numpy(), trades.side.to_numpy(), trades.price.to_numpy(), trades.shares.to_numpy()
    k, n = 0, len(tts)
    last_mid = np.nan
    for j in range(len(grid)):
        while k < n and tts[k] <= grid[j]:           # trades since the last re-quote hit the orders left resting then
            ours = +1 if tside[k] < 0 else -1        # a taker sell meets our buy order, a taker buy meets our sell order
            q = quote[ours]
            if q is not None:
                through = (tpx[k] < q[0] - EPS) if ours > 0 else (tpx[k] > q[0] + EPS)
                got = 0.0
                if through:
                    got = q[2]
                elif abs(tpx[k] - q[0]) <= EPS:
                    q[1] -= tsh[k]
                    if q[1] < 0:
                        got, q[1] = min(q[2], -q[1]), 0.0
                if got > 0:
                    pos += ours * got
                    cash -= ours * got * q[0]
                    volume += got * q[0]
                    rebate += rebate_rate * fee_rate * q[0] * (1 - q[0]) * got
                    fills += 1
                    q[2] -= got
                    if q[2] <= EPS:
                        quote[ours] = None
            k += 1
        if not (bid[j] == bid[j] and ask[j] == ask[j]):   # no two-sided book: pull both orders
            quote = {+1: None, -1: None}
            continue
        mid = last_mid = (bid[j] + ask[j]) / 2
        size = max(QUOTE_USD / mid, 5.0)
        max_pos_usd = max(max_pos_usd, abs(pos) * mid)
        for ours, px, ahead in ((+1, bid[j], bsz[j]), (-1, ask[j], asz[j])):
            if ours not in sides:
                continue
            allowed = ours * pos < cap_quotes * size - EPS    # room left on this side of the position cap
            q = quote[ours]
            if not allowed:
                quote[ours] = None
            elif q is None or abs(q[0] - px) > EPS:           # not resting, or the best price moved: join its back
                quote[ours] = [px, ahead, size]
    mark = pos * last_mid if pos else 0.0
    # dumping the position: sell at the last bid / buy back at the last offer, paying the taker fee
    last = np.flatnonzero((bid == bid) & (ask == ask))
    exit_px = (bid[last[-1]] if pos > 0 else ask[last[-1]]) if len(last) else np.nan
    dump = pos * exit_px - abs(pos) * fee_rate * exit_px * (1 - exit_px) if pos else 0.0
    return {"pos": pos, "cash": cash, "fills": fills, "volume_usd": volume, "end_pos_usd": mark, "max_pos_usd": max_pos_usd, "pnl_mid": cash + mark,
            "pnl_dumped": cash + dump, "rebate": rebate, "quoted_seconds": int(((bid == bid) & (ask == ask)).sum()),
            "avg_mid": float(np.nanmean((bid + ask) / 2)) if len(last) else np.nan}


def run(mkts: pd.DataFrame, days: list[str], name: str, note: str = "") -> str:
    """mkts: market_id, question, token_a (Yes), token_b (No), fee_type, fee_rate, rebate_rate."""
    rows = []
    for day in days:
        t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
        grid = np.arange(t0, t0 + 86400 * 10**6, 10**6)
        for m in mkts.itertuples():
            top = arb.tops(m.token_a, grid)
            if top is None:
                continue
            res = simulate(top, grid, tape(m.token_a, m.token_b, day), m.fee_rate, m.rebate_rate)
            rows.append({"day": day, "market_id": m.market_id, "question": m.question, "fee_type": m.fee_type, **res})
    d = pd.DataFrame(rows)
    d["band"] = pd.cut(d.avg_mid, [0, .05, .2, .8, .95, 1], labels=["a <5c", "b 5-20c", "c 20-80c", "d 80-95c", "e >95c"]).astype(str)
    d.to_parquet(config.DATA / f"maker_{name}.parquet")
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.2f}") + "\n```\n"

    def table(by):
        g = d.groupby(by)
        per = g.pnl_dumped
        return pd.DataFrame({"market_days": g.size(), "traded": g.fills.apply(lambda f: int((f > 0).sum())), "fills": g.fills.sum(),
                             "volume_usd": g.volume_usd.sum(), "pnl_mid": g.pnl_mid.sum(), "pnl_dumped": per.sum(),
                             "rebate": g.rebate.sum(), "share_profitable": per.apply(lambda p: (p[p != 0] > 0).mean()),
                             "worst": per.min(), "best": per.max(),
                             "t": per.mean() / (per.std() / np.sqrt(g.size()))}).reset_index()

    out = [f"# Passive maker backtest: {name}\n", note,
           f"\n${QUOTE_USD:,.0f} a side at the best bid and offer, re-priced once a second, position capped at "
           f"{CAP_QUOTES} quotes. `pnl_mid`: position valued at the last mid. `pnl_dumped`: position sold into the book "
           "with the taker fee (the number to trust). `rebate` is extra and not included. `t` treats each market-day as "
           "one observation.\n",
           "## All markets\n", fmt(table(["day"])), "## By price of the token\n", fmt(table(["band"])),
           "## Worst and best market-days\n",
           fmt(d.sort_values("pnl_dumped").pipe(lambda x: pd.concat([x.head(8), x.tail(8)])).assign(question=lambda x: x.question.str[:50])[
               ["day", "question", "fills", "volume_usd", "max_pos_usd", "pnl_mid", "pnl_dumped"]])]
    path = config.ROOT / "reports" / f"maker_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
