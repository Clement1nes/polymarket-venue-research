"""Simulate one marketable fill-and-kill buy per signal, latency and size, and its exit at each horizon.

A signal says: at time t0 (the post's creation time) buy `token` (the Yes or the No token of a market).
  entry  the order reaches the book at t0 + latency (+ the venue's hold on sports markets) and takes recorded asks
         up to a limit set from what was known at t0: best ask at t0 + MAX_SLIP, and never above the estimated fair
         value - MIN_EDGE when the signal carries one. Whatever does not fill is killed.
  exit   `horizon` seconds after entry, everything bought is sold into the recorded bids. Shares the bids cannot
         absorb are valued at zero and counted in `unsold`.
  fees   taker fee on both legs, from the market's own fee schedule.
Our own order's footprint is not replayed into later books (its resting size was really taken by someone else,
later); with entry and exit on opposite sides of the book this matters only for sizes near the whole visible depth.
"""
import pandas as pd

from . import book, config, bookarchive


def _us(t) -> int:
    return int(pd.Timestamp(t).value // 1000)


def _mid(state):
    return (state[0][0][0] + state[1][0][0]) / 2 / book.SCALE if state and state[0] and state[1] else None


def simulate(signals: pd.DataFrame, l2_paths=bookarchive.l2_paths) -> pd.DataFrame:
    """signals: signal_id, source, t0, token, market_id, event_id, fee_type, fee_rate, min_size, impact_frac (NaN if none).
    Returns one row per signal x latency x size x horizon with a `status`:
      ok            entered and exited on recorded books (pnl_net is real)
      no_data       no L2 file for the token that day          no_book       no trustworthy book at t0 or at entry
      no_fill       nothing on offer under the limit           no_exit_book  entered, but no book at the exit time
      wide_spread   book at t0 wider than MAX_SPREAD or without a bid: no order sent
    """
    rows = []
    for token, grp in signals.groupby("token", sort=False):
        plan = []  # (signal, t0, {latency: entry time})
        for s in grp.itertuples():
            t0 = _us(s.t0)
            delay = getattr(s, "match_delay_s", float("nan"))  # the market's own hold, when the signal carries it
            if delay != delay:
                delay = next((d for k, d in config.EXTRA_MATCH_DELAY_S.items() if s.fee_type.startswith(k)), 0.0)
            plan.append((s, t0, {L: t0 + int((L + delay) * 1e6) for L in config.LATENCIES_S}))
        queries = sorted({q for _, t0, ent in plan for q in
                          [t0, *(t0 + h * 10**6 for h in config.HORIZONS_S),
                           *ent.values(), *(e + h * 10**6 for e in ent.values() for h in config.HORIZONS_S)]})
        paths = l2_paths(token, queries[0], queries[-1])
        l2 = book.load_l2(paths) if paths else None
        state = dict(zip(queries, book.book_states(l2, queries))) if l2 else {}

        for s, t0, ent in plan:
            base = {"signal_id": s.signal_id, "source": s.source, "t0": s.t0, "token": token, "market_id": s.market_id,
                    "event_id": s.event_id, "fee_type": s.fee_type}
            pre = state.get(t0)
            mid0 = _mid(pre)
            for L, te in ent.items():
                at_entry = state.get(te)
                for size in config.SIZES_USD:
                    rec = {**base, "latency_s": L, "size_usd": size, "mid_t0": mid0}
                    if not l2:
                        status = "no_data"
                    elif not pre or not pre[1] or not at_entry:
                        status = "no_book"
                    elif not pre[0] or pre[1][0][0] - pre[0][0][0] > round(config.MAX_SPREAD * book.SCALE):
                        status = "wide_spread"  # decided from the book at post time: no order is sent
                    else:
                        limit = pre[1][0][0] + round(config.MAX_SLIP * book.SCALE)
                        if s.impact_frac == s.impact_frac:  # not NaN: the signal estimates how far the price should go
                            ref = mid0 if mid0 is not None else pre[1][0][0] / book.SCALE
                            fair = ref + s.impact_frac * (1 - ref)
                            limit = min(limit, round((fair - config.MIN_EDGE) * book.SCALE))
                        shares, cost, w = book.fak_buy(at_entry[1], size, limit)
                        rec.update(ask_t0=pre[1][0][0] / book.SCALE, bid_t0=pre[0][0][0] / book.SCALE if pre[0] else None,
                                   ask_entry=at_entry[1][0][0] / book.SCALE if at_entry[1] else None,
                                   limit=limit / book.SCALE)
                        if shares < max(s.min_size, 1e-9):
                            status = "no_fill"
                        else:
                            status = "entered"
                            fee_in = book.fee(s.fee_rate, w)
                            rec.update(shares=shares, cost=cost, fee_in=fee_in, avg_px=cost / shares)
                    for h in config.HORIZONS_S:
                        row = {**rec, "horizon_s": h, "status": status,
                               "mid_move": (_mid(state.get(t0 + h * 10**6)) or float("nan")) - (mid0 or float("nan"))}
                        if status == "entered":
                            at_exit = state.get(te + h * 10**6)
                            if not at_exit:
                                row["status"] = "no_exit_book"
                            else:
                                sold, proceeds, w2 = book.fak_sell(at_exit[0], shares)
                                fee_out = book.fee(s.fee_rate, w2)
                                row.update(status="ok", unsold=shares - sold, proceeds=proceeds, fee_out=fee_out,
                                           pnl_gross=proceeds - cost, pnl_net=proceeds - fee_out - cost - fee_in)
                        rows.append(row)
    return pd.DataFrame(rows)
