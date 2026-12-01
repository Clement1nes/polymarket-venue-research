"""What a recorded book had on offer for one side at set offsets from a moment, and the first second a book moved."""
import numpy as np

from . import book, bookarchive

SHIFT = 0.05


def first_shift(mids: np.ndarray, grid_s: np.ndarray, shift: float = SHIFT):
    """The first second whose mid differs by `shift` or more from the mid 10 seconds earlier."""
    if len(mids) <= 10:
        return None
    hit = np.flatnonzero(np.abs(mids[10:] - mids[:-10]) >= shift - 1e-9)
    return int(grid_s[10 + hit[0]]) if len(hit) else None


def ladder_take(token: str, fee_rate: float, yes_wins: bool, t_s: int, offsets=(-10, 0.5, 1, 2, 3, 6, 10)) -> list[dict]:
    """At each offset from T: everything on offer for the certain side at 99c or less, level by level: shares,
    money spent, profit at $1 a share after the taker fee, and the best price. [] if there is no book."""
    qs = [int((t_s + o) * 10**6) for o in offsets]
    paths = bookarchive.l2_paths(token, qs[0] - 60 * 10**6, qs[-1])
    l2 = book.load_l2(paths) if paths else None
    if not l2:
        return []
    S, out = book.SCALE, []
    for o, st in zip(offsets, book.book_states(l2, qs)):
        rec = {"offset_s": o, "best": None, "shares": 0.0, "spent": 0.0, "profit": 0.0}
        if st is not None:
            bids, asks = st
            ladder = asks if yes_wins else [(S - p, s) for p, s in bids]
            if ladder:
                rec["best"] = ladder[0][0] / S
            for p, s in ladder:
                if p > round(0.99 * S):
                    break
                px = p / S
                rec["shares"] += s
                rec["spent"] += s * px
                rec["profit"] += s * (1 - px) - s * fee_rate * px * (1 - px)
        out.append(rec)
    return out
