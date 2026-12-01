"""Does following large trades pay? The markout study found the price keeps moving in the direction of $2k+ trades.

A burst of taker trades on one side of a market within a second is one "sweep". Every sweep above a size is a
signal to buy the same outcome right after it, through the same execution simulator as every other strategy here:
a fill-and-kill order arriving `latency` seconds after the sweep, real recorded asks, taker fees on both legs.
Small sweeps are traded the same way as a control: they should lose the spread and fees and nothing else, so the
gap between large and small is what the size of the trade tells us.
"""
import numpy as np
import pandas as pd

from . import maker

BUCKETS = ((20, 200, "c $20-200 (control)"), (2_000, 10_000, "b $2k-10k"), (10_000, float("inf"), "a $10k+"))
COOLDOWN_S = 60
MAX_PER_MARKET_DAY = 40     # of each bucket, so a few busy games do not become the whole sample


def sweeps(tape: pd.DataFrame) -> pd.DataFrame:
    """Consecutive trades on the same side less than 1 s apart, merged: t (us, the last print), side, usd, shares."""
    if not len(tape):
        return pd.DataFrame(columns=["t", "side", "usd", "shares"])
    new = (tape.side != tape.side.shift()) | (tape.ts.diff() > 1_000_000)
    g = tape.assign(usd=tape.price * tape.shares).groupby(new.cumsum())
    return pd.DataFrame({"t": g.ts.last(), "side": g.side.first(), "usd": g.usd.sum(), "shares": g.shares.sum()}).reset_index(drop=True)


def signals(mkts: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    """mkts: market_id, question, token_a, token_b, event_id, fee_type, fee_rate, min_size (+ match_delay_s).
    A sweep that bought the first token (or sold the second) is followed by buying the first token, and the mirror."""
    out = []
    for day in days:
        for m in mkts.itertuples():
            sw = sweeps(maker.tape(m.token_a, m.token_b, day))
            for lo, hi, label in BUCKETS:
                last, n = -np.inf, 0
                for s in sw[(sw.usd >= lo) & (sw.usd < hi)].itertuples():
                    if s.t - last < COOLDOWN_S * 1e6 or n >= MAX_PER_MARKET_DAY:
                        continue
                    last, n = s.t, n + 1
                    out.append({"signal_id": f"{m.market_id}:{s.t}:{label[0]}", "source": label,
                                "t0": pd.Timestamp(int(s.t), unit="us", tz="UTC"), "token": m.token_a if s.side > 0 else m.token_b,
                                "market_id": m.market_id, "event_id": m.event_id, "question": m.question,
                                "fee_type": m.fee_type, "fee_rate": m.fee_rate, "min_size": m.min_size, "impact_frac": np.nan,
                                "match_delay_s": getattr(m, "match_delay_s", np.nan), "sweep_usd": s.usd})
    return pd.DataFrame(out)
