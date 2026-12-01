"""Who moves first, the post or the market? A measurement, not a backtest: no orders, no P&L.

For each (post, market it is about) the market's price is read from the recorded L2 book at fixed offsets around the
post's creation time. The same is done at placebo times: the same market 5-20 minutes away from the post, so in the
same phase of the same game. A post that carries news the market did not have shows a move AFTER it and a quiet
minute before; a post that trails the market shows the move BEFORE it; an unrelated post looks like its placebo.

Price here is the mid when the book has two sides, otherwise the one side there is (a settled token has only bids
near 1.00 or only asks near 0.00). It is a level for measuring, never a price anyone is assumed to trade at.
"""
import numpy as np
import pandas as pd

from . import book, config, bookarchive

OFFSETS_S = (-300, -60, -30, -10, 0, 3, 6, 10, 30, 60, 300)
MOVE = 0.03   # a move worth chasing: 3c, about the cost of a round trip in a tight mid-priced book
QUIET = 0.01


def _px(state):
    if not state:
        return np.nan
    bids, asks = state
    if bids and asks:
        return (bids[0][0] + asks[0][0]) / 2 / book.SCALE
    return (bids or asks)[0][0] / book.SCALE if (bids or asks) else np.nan


def pairs_from(posts: pd.DataFrame, matcher, cache: dict | None = None, k: int = 3) -> pd.DataFrame:
    """(post, market) pairs to time. With a Jev cache: the pairs Jev judged the post to be about (about >= 0.7;
    unscored posts are left out). Without: every word-match candidate, which is noisy, so read it against placebo."""
    from . import jev, signals
    by_id = {m.market_id: m for m in matcher.m.itertuples()}
    rows = []
    for post, ids, specs in signals.jev_jobs(posts, matcher):
        rec = cache.get(jev._key(*jev.build_request(post, specs))) if cache is not None else None
        if cache is not None and not rec:
            continue
        for i, mid in enumerate(ids[: None if rec else k]):
            if rec is None or rec["answers"][f"m{i}_about"]["noul"] >= config.NOUL_YES:
                rows.append({"post_id": post.post_id, "handle": post.handle, "t0": post.t_post, "market_id": mid,
                             "token": by_id[mid].token_a, "question": by_id[mid].question, "text": post.text[:160]})
    return pd.DataFrame(rows)


def measure(pairs: pd.DataFrame, placebo_per: int = 4, seed: int = 7) -> pd.DataFrame:
    """pairs: post_id, handle, t0, market_id, token (one token per market), question.
    Returns one row per pair and per placebo with the price at each offset (columns p-300 ... p300)."""
    rng = np.random.default_rng(seed)
    rows = []
    for token, grp in pairs.groupby("token", sort=False):
        real = [int(t.value // 1000) for t in grp.t0]
        items = [(r._asdict(), t, "post") for r, t in zip(grp.itertuples(index=False), real)]
        for rec, t, _ in list(items):
            made = tries = 0
            while made < placebo_per and tries < 40:
                tries += 1
                tp = t + int(rng.choice([-1, 1]) * rng.uniform(300, 1200) * 1e6)
                if all(abs(tp - x) >= 300e6 for x in real):  # not inside another post's window on this market
                    items.append((rec, tp, "placebo"))
                    made += 1
        queries = sorted({t + o * 10**6 for _, t, _ in items for o in OFFSETS_S})
        paths = bookarchive.l2_paths(token, queries[0], queries[-1])
        l2 = book.load_l2(paths) if paths else None
        if not l2:
            continue
        state = dict(zip(queries, book.book_states(l2, queries)))
        for rec, t, kind in items:
            rows.append({**rec, "kind": kind, "t": pd.Timestamp(t, unit="us", tz="UTC"),
                         **{f"p{o}": _px(state[t + o * 10**6]) for o in OFFSETS_S}})
    return pd.DataFrame(rows)


def summarize(m: pd.DataFrame, by=("kind",)) -> pd.DataFrame:
    m = m.dropna(subset=["p-60", "p0", "p60"]).copy()
    pre, post, late = (m.p0 - m["p-60"]).abs(), (m.p60 - m.p0).abs(), (m.p60 - m.p6).abs()
    m["market_first"] = pre >= MOVE                         # the move was in the minute before the post
    m["post_first"] = (post >= MOVE) & (pre < QUIET)        # quiet before, move in the minute after
    m["left_after_6s"] = (late >= MOVE) & (pre < QUIET)     # and still 3c of it to come 6 s after the post
    m["pre60"], m["post60"] = pre, post
    g = m.groupby(list(by))
    return pd.DataFrame({"pairs": g.size(), "market_first": g.market_first.mean(), "post_first": g.post_first.mean(),
                         "left_after_6s": g.left_after_6s.mean(), "mean_move_before": g.pre60.mean(),
                         "mean_move_after": g.post60.mean()}).reset_index()


def report(m: pd.DataFrame, name: str, note: str = "") -> str:
    fmt = lambda d: "```\n" + d.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```\n"
    by_handle = summarize(m, by=("handle", "kind"))
    out = [f"# Post vs market timing: {name}\n", note,
           f"\nA move is {MOVE:.2f} or more in 60 s; quiet is under {QUIET:.2f}. `market_first`: the market moved in the "
           "minute before the post. `post_first`: quiet before, moved in the minute after. `left_after_6s`: quiet before "
           "and the move still to come 6 s after the post. Placebo rows are the same markets 5-20 minutes away: a "
           "share no higher than its placebo is chance.\n",
           "## All pairs\n", fmt(summarize(m)), "## By account\n", fmt(by_handle[by_handle.pairs >= 5])]
    first = m[(m.kind == "post")].dropna(subset=["p-60", "p0", "p60"])
    first = first[((first.p60 - first.p0).abs() >= MOVE) & ((first.p0 - first["p-60"]).abs() < QUIET)]
    cols = ["handle", "t", "question"] + [f"p{o}" for o in (-60, -10, 0, 3, 6, 10, 30, 60, 300)]
    out += ["## Every pair where the market was quiet before the post and moved after it\n",
            fmt(first.assign(question=first.question.str[:40], t=first.t.dt.strftime("%m-%d %H:%M:%S"))[cols])]
    path = config.ROOT / "reports" / f"latency_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    m.to_parquet(config.DATA / f"latency_{name}.parquet")
    return str(path)
