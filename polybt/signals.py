"""Turn posts into trade signals: the Jev strategy, the keyword baseline and the random-entry baseline.

Every signal is built walking the posts in posting order and reading only that post and earlier ones.
A signal: at t0 (post creation) buy `token`. Columns match what sim.simulate expects.
"""
import re

import numpy as np
import pandas as pd

from . import config, jev

NEWS_RE = re.compile(r"\b(breaking|just in|developing|urgent|alert)\b", re.I)
POS_RE = re.compile(r"\b(wins?|won|elected|re-?elected|confirm(s|ed)|approv(es|ed)|pass(es|ed)|sign(s|ed)|agree(s|d)|"
                    r"announc(es|ed)|secures?|advances?|projected to win|declared the winner)\b", re.I)
NEG_RE = re.compile(r"\b(loses?|lost|concedes?|defeated|reject(s|ed)|fail(s|ed)|block(s|ed)|den(ies|ied)|"
                    r"withdraws?|drops? out|cancel(s|led|ed))\b", re.I)
# Expected share of the remaining distance to 1.00 that a bought token travels, per impact level. Priors, NOT fitted:
# the report's "move by impact level" table is what calibrates them, on data not used to judge the strategy.
IMPACT_FRAC = [0.0, 0.05, 0.2, 0.5, 0.9]


def _signal(post, m, buy_yes: bool, source: str, impact_frac=np.nan) -> dict:
    return {"signal_id": f"{source}:{post.post_id}:{m.market_id}", "source": source, "t0": post.t_post,
            "post_id": post.post_id, "token": m.token_a if buy_yes else m.token_b, "side": "yes" if buy_yes else "no",
            "market_id": m.market_id, "event_id": m.event_id, "question": m.question, "fee_type": m.fee_type,
            "fee_rate": m.fee_rate, "min_size": m.min_size, "impact_frac": impact_frac, "text": post.text[:200]}


class _Cooldown:
    """Only the first signal per market and side in COOLDOWN_S counts: later posts on a story are not news."""

    def __init__(self):
        self.last = {}

    def fresh(self, market_id, side, t) -> bool:
        k = (market_id, side)
        if k in self.last and (t - self.last[k]).total_seconds() < config.COOLDOWN_S:
            return False
        self.last[k] = t
        return True


def keyword_signals(posts: pd.DataFrame, matcher) -> pd.DataFrame:
    """Baseline with no model: a post shouting 'breaking' with a win-type or lose-type verb, traded on the single
    best word-match market, Yes for win-type and No for lose-type. Crude on purpose."""
    cool, out = _Cooldown(), []
    for post in posts.itertuples():
        pos, neg = bool(POS_RE.search(post.text)), bool(NEG_RE.search(post.text))
        if not NEWS_RE.search(post.text) or pos == neg:
            continue
        cands = matcher.candidates(post.text, post.t_post, k=1)
        if cands:
            m = matcher.m.iloc[cands[0][0]]
            if cool.fresh(m.market_id, pos, post.t_post):
                out.append(_signal(post, m, pos, "keyword"))
    return pd.DataFrame(out)


def jev_jobs(posts: pd.DataFrame, matcher) -> list:
    """(post, market ids, market questions) for every post with at least one candidate market open at post time."""
    jobs = []
    for post in posts.itertuples():
        rows = [matcher.m.iloc[i] for i, _ in matcher.candidates(post.text, post.t_post)]
        if rows:
            jobs.append((post, [r.market_id for r in rows],
                         [r.question if r.get("outcome_a", "Yes") == "Yes"
                          else (r.question, r.event_title, r.outcome_a, r.outcome_b) for r in rows]))
    return jobs


def jev_signals(posts: pd.DataFrame, matcher, cache: dict | None = None, strict_author: bool = False,
                source: str | None = None) -> pd.DataFrame:
    """The decision, in code, from Jev's judgments. Thresholds are TypeSafe's 0.7 / 0.3 starting values, untuned.

    post     reports_event >= 0.7   something happened              (newsworthiness)
             stated_as_fact >= 0.7, satire <= 0.3                   (credibility)
             presented_as_new > 0.3 not clearly a follow-up         (novelty, with the cooldown below)
    `strict_author` also requires reliable_author >= 0.7 (source "jev_strict"). It is not in the main rule: the
    40-post probe of 2026-11-16 (answers only, before any Jev trade was simulated) put fast wire relays such as
    @DeItaone and @FirstSquawk at 0.3-0.4, because a handle and a follower count do not show an account's record.
    That fails the skill's human test, so the judgment is kept as a reported variant, not as the gate.
    market   about >= 0.7           and exactly one clear direction: yes >= 0.7 with no <= 0.3 buys Yes; the mirror
             buys No; anything else (both, neither, or in between) is no trade
             P(impact >= Large) >= 0.5
    A post Jev was not asked about, or whose call failed, produces nothing.
    """
    cache = jev.load_cache() if cache is None else cache
    by_market = {m.market_id: m for m in matcher.m.itertuples()}
    cool, out = _Cooldown(), []
    for post, market_ids, market_qs in jev_jobs(posts, matcher):
        rec = cache.get(jev._key(*jev.build_request(post, market_qs)))
        if not rec:
            continue
        a = rec["answers"]
        n = lambda k: a[k]["noul"]
        if not (n("reports_event") >= config.NOUL_YES and n("stated_as_fact") >= config.NOUL_YES
                and n("satire") <= config.NOUL_NO and n("presented_as_new") > config.NOUL_NO
                and (not strict_author or n("reliable_author") >= config.NOUL_YES)):
            continue
        for i, mid in enumerate(market_ids):
            yes, no = n(f"m{i}_yes"), n(f"m{i}_no")
            buy_yes = yes >= config.NOUL_YES and no <= config.NOUL_NO
            buy_no = no >= config.NOUL_YES and yes <= config.NOUL_NO
            probs = {int(k): v for k, v in a[f"m{i}_impact"]["probabilities"].items()}
            if n(f"m{i}_about") < config.NOUL_YES or not (buy_yes or buy_no) \
                    or sum(v for k, v in probs.items() if k >= jev.LARGE) < 0.5:
                continue
            frac = sum(v * IMPACT_FRAC[k] for k, v in probs.items())
            if n(f"m{i}_settled") >= config.NOUL_YES:
                frac = max(frac, IMPACT_FRAC[-1])
            if cool.fresh(mid, buy_yes, post.t_post):
                out.append(_signal(post, by_market[mid], buy_yes, source or ("jev_strict" if strict_author else "jev"), frac))
    return pd.DataFrame(out)


def random_signals(like: pd.DataFrame, per_signal: int = 20, seed: int = 7) -> pd.DataFrame:
    """Random-entry baseline: for each real signal, `per_signal` random moments on the same token and UTC day, at
    least an hour from any real signal on that market. Same side, same sizes, same costs; only the timing is random,
    so the gap between a strategy and this baseline is what the timing (the news) is worth."""
    rng = np.random.default_rng(seed)
    real = like.groupby("market_id").t0.apply(list).to_dict()
    out = []
    for s in like.itertuples():
        day = s.t0.floor("D")
        made = tries = 0
        while made < per_signal and tries < per_signal * 20:
            tries += 1
            t = day + pd.Timedelta(seconds=float(rng.uniform(300, 86400 - 3600 - 120)))
            if all(abs((t - r).total_seconds()) >= 3600 for r in real[s.market_id]):
                out.append({**s._asdict(), "signal_id": f"random:{s.signal_id}:{made}", "source": f"random~{s.source}",
                            "t0": t, "impact_frac": np.nan})
                made += 1
    return pd.DataFrame(out).drop(columns=["Index"], errors="ignore")
