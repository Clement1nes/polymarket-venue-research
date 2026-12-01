"""The unconditional news test: every post of a fixed list of headline accounts, whether or not a market moved.

README, "The unconditional test", fixes the rules. Steps:
  candidates   words pick up to MAX_MARKETS live narrative markets a post might be about (two shared words, one rare)
  judge        one Jev call per post: has something just happened? and, per candidate market, is the post about
               it, does it push Yes up, does it push Yes down
  signals      about >= 0.7, just happened >= 0.7, one direction >= 0.7 with the other <= 0.3; the first such post
               per market and direction in an hour
  trade        bought LAT seconds after the post at the recorded offers, sold at the recorded bids later
"""
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from . import book, config, jumps

MAX_MARKETS, LATS, HOLDS, USD, VERSION = 6, (0.5, 1, 3, 6, 30), (300, 1800), 100.0, "pipeline/v1"
NEW_EVENT = jumps.POST_QS["new_event"]


def market_questions(question: str) -> dict:
    """The three judgments about one market. The market is named in the question itself: each question in a
    request is answered on its own."""
    return {
        "about": (f'Does `post.text` report news about the subject of this prediction market: "{question}"?', jumps.ABOUT[1]),
        "yes_up": (f'Does `post.text` report a development that makes a Yes answer more likely for this prediction market: "{question}"?',
                   jumps.POST_QS["yes_up"][1]),
        "yes_down": (f'Does `post.text` report a development that makes a Yes answer less likely for this prediction market: "{question}"?',
                     jumps.POST_QS["yes_down"][1]),
    }


class Candidates:
    """Live markets that share two words with a post, at least one of them rare; best first by the rarity shared."""

    def __init__(self, markets: pd.DataFrame):
        self.m = markets.reset_index(drop=True)
        self.words = [jumps.words(q) for q in self.m.question]
        df = Counter(w for s in self.words for w in s)
        n = len(self.m)
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}
        self.rare = {w for w, c in df.items() if c <= max(3, 0.01 * n)}
        self.index = defaultdict(list)
        for i, s in enumerate(self.words):
            for w in s & self.rare:
                self.index[w].append(i)
        self.born = self.m.created_at.astype("int64").to_numpy()
        self.died = self.m.closed_at.astype("int64").where(self.m.closed_at.notna(), np.iinfo("int64").max).to_numpy()

    def for_post(self, text: str, t: pd.Timestamp, k: int = MAX_MARKETS) -> list[int]:
        pw, ns = jumps.words(text), t.value
        hits = {i for w in pw & self.rare for i in self.index[w]}
        scored = []
        for i in hits:
            common = self.words[i] & pw
            if len(common) >= 2 and self.born[i] < ns < self.died[i]:
                scored.append((-sum(self.idf[w] for w in common), i))
        return [i for _, i in sorted(scored)[:k]]


def signals(judged: pd.DataFrame, cooldown_s: int = config.COOLDOWN_S) -> pd.DataFrame:
    """judged: one row per post and candidate market with t_ms, market_id, about, yes_up, yes_down, new_event.
    The first qualifying post per market and direction in `cooldown_s`."""
    j = judged.assign(dir=[jumps.direction(r) for r in judged[["about", "yes_up", "yes_down"]].to_dict("records")])
    j = j[(j["dir"] != 0) & (j.new_event >= config.NOUL_YES)].sort_values("t_ms")
    keep, last = [], {}
    for r in j.itertuples():
        key = (r.market_id, r.dir)
        if r.t_ms - last.get(key, -10**18) >= cooldown_s * 1000:
            last[key] = r.t_ms
            keep.append(r.Index)
    return j.loc[keep]


def ladders(state, side: int):
    """(what can be bought from, what can be sold to) for Yes (+1) or No (-1) of a Yes-token book."""
    bids, asks = state
    S = book.SCALE
    return (asks, bids) if side > 0 else ([(S - p, s) for p, s in bids], [(S - p, s) for p, s in asks])


def queries(t_us: int) -> list[int]:
    """Every moment whose book one entry needs: when the post is seen, each latency's arrival, each exit."""
    entries = [t_us + int(L * 1e6) for L in LATS]
    return [t_us] + entries + [e + H * 10**6 for e in entries for H in HOLDS]


def trade(states: dict, t_us: int, side: int, fee_rate: float, lats=LATS) -> list[dict]:
    """One row per latency. `states`: book (bids, asks) by microsecond, or None."""
    out, s0 = [], states.get(t_us)
    for L in lats:
        e = t_us + int(L * 1e6)
        tr, s1 = {"latency_s": L, "status": "no book"}, states.get(e)
        if s0 and s0[0] and s0[1]:                    # what the round trip looked like to cost when the post appeared
            buy, sell = ladders(s0, side)
            ask, bid = buy[0][0] / book.SCALE, sell[0][0] / book.SCALE
            tr.update(seen_ask=ask, seen_bid=bid, est_cost=(ask - bid) / ask + 2 * fee_rate * (1 - ask))
        if s0 and s1 and s0[0] and s0[1] and s1[0] and s1[1]:
            if (s1[1][0][0] - s1[0][0][0]) / book.SCALE > config.MAX_SPREAD:
                tr["status"] = "wide book"
            else:
                limit = ladders(s0, side)[0][0][0] + round(config.MAX_SLIP * book.SCALE)       # 3c above the offer seen with the post
                shares, cost, w = book.fak_buy(ladders(s1, side)[0], USD, limit)
                if shares <= 0:
                    tr["status"] = "price gone"
                else:
                    fee_in = book.fee(fee_rate, w)
                    tr.update(status="filled", px=cost / shares, shares=shares, spent=cost + fee_in)
                    for H in HOLDS:
                        sx = states.get(e + H * 10**6)
                        if sx and sx[0] and sx[1]:
                            _, proceeds, w2 = book.fak_sell(ladders(sx, side)[1], shares)
                            tr[f"pnl_{H}s"] = proceeds - book.fee(fee_rate, w2) - cost - fee_in
        out.append(tr)
    return out
