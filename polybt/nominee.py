"""Posts scored by Jev as a signal for the 2028 nomination markets.

These markets drift over weeks rather than jump (56 daily moves of 2c+ in 15,886 market-days, but Ossoff went
6c -> 26c and Newsom 25c -> 10c in five months), so this is a daily signal, not a race.

Candidates: the twelve people priced at 2c or more for a nomination on 2026-06-01 (known then).
Posts: twelve political news accounts, every post naming a candidate (scripts/nominee_pull.py).
Jev reads each post once per candidate it names and makes four judgments; the decision is code:

  about >= 0.7 and helps >= 0.7 and hurts <= 0.3  ->  +1 (good news for the candidate's nomination chances)
  about >= 0.7 and hurts >= 0.7 and helps <= 0.3  ->  -1
  anything else                                   ->   0

RULES, fixed before any price was compared with a score (2026-11-17):
  - a candidate's daily net score is the sum of those signs over the posts of one UTC day;
  - a signal day is a net score of +2 or more (buy Yes) or -2 or less (buy No): two posts agreeing, not one;
  - the position is opened at 00:00 UTC of the next day, when every post of the day has been seen, and held 7
    days; no new position in the same candidate and direction while one is open.
jev-1.14.0 was released 2026-10-14: posts after that date cannot be coloured by what the model knows of later
events; earlier ones might be, so results are also shown for 15 Oct onward alone.
"""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

from . import config

VERSION = "nominee/v1"
CACHE = config.DATA / "jev_nominee.jsonl"
USD_PER_INPUT_TOKEN = 0.042 / 1e6
NET_SCORE, HOLD_DAYS = 2, 7

# name -> (pattern in the post, party, name in the market question)
CANDIDATES = {
    "JD Vance": (r"\bvance\b", "Republican", "J.D. Vance"), "Marco Rubio": (r"\brubio\b", "Republican", "Marco Rubio"),
    "Gavin Newsom": (r"\bnewsom\b", "Democratic", "Gavin Newsom"),
    "Alexandria Ocasio-Cortez": (r"ocasio-cortez|\baoc\b", "Democratic", "Alexandria Ocasio-Cortez"),
    "Kamala Harris": (r"\bkamala\b|\bharris\b", "Democratic", "Kamala Harris"), "Tucker Carlson": (r"tucker carlson", "Republican", "Tucker Carlson"),
    "Jon Ossoff": (r"\bossoff\b", "Democratic", "Jon Ossoff"), "Pete Buttigieg": (r"\bbuttigieg\b", "Democratic", "Pete Buttigieg"),
    "Ron DeSantis": (r"\bdesantis\b", "Republican", "Ron DeSantis"), "Andy Beshear": (r"\bbeshear\b", "Democratic", "Andy Beshear"),
    "Rahm Emanuel": (r"rahm emanuel|\bemanuel\b", "Democratic", "Rahm Emanuel"), "James Talarico": (r"\btalarico\b", "Democratic", "James Talarico"),
}

QUESTIONS = {
    "about": ("Is `post.text` about `candidate`?", {
        "true": "The post reports news, a poll, a statement or an analysis that concerns this person.",
        "false": "The person is named only in passing, in a list, or as the source of a remark about something else."}),
    "helps": ("Does `post.text` report something that makes `candidate` more likely to win the `party` nomination for president in 2028?", {
        "true": "A strong poll for them, a notable endorsement, an election win, a step toward running, praise from their party's voters, "
                "or a setback for a rival that leaves them better placed.",
        "false": "Nothing in it improves their standing in that race: neutral news, bad news for them, or a matter unrelated to the race."}),
    "hurts": ("Does `post.text` report something that makes `candidate` less likely to win the `party` nomination for president in 2028?", {
        "true": "A weak poll for them, a scandal or gaffe, an election loss, a sign they will not run, criticism from their party's voters, "
                "or a gain for a rival at their expense.",
        "false": "Nothing in it damages their standing in that race: neutral news, good news for them, or a matter unrelated to the race."}),
    "new_event": ("Does `post.text` report that something has just happened?", {
        "true": "It states that a specific event took place or was announced, such as a result, a poll release, an endorsement or a statement.",
        "false": "It is opinion, analysis, a forecast, a question, or a reminder of something scheduled for later."}),
}


def pairs(posts: pd.DataFrame) -> pd.DataFrame:
    """One row per post and candidate it names."""
    rows = []
    for p in posts.itertuples():
        for name, (pat, party, _) in CANDIDATES.items():
            if re.search(pat, p.text, re.IGNORECASE):
                rows.append({"post_id": int(p.post_id), "t_post": p.t_post, "handle": p.handle, "text": p.text, "candidate": name, "party": party})
    return pd.DataFrame(rows)


def sign(about: float, helps: float, hurts: float) -> int:
    if about < config.NOUL_YES:
        return 0
    if helps >= config.NOUL_YES and hurts <= config.NOUL_NO:
        return 1
    if hurts >= config.NOUL_YES and helps <= config.NOUL_NO:
        return -1
    return 0


def load_cache() -> dict:
    return {(r["post_id"], r["candidate"]): r for r in config.read_jsonl(CACHE) if r.get("version") == VERSION}


def score(pr: pd.DataFrame, budget_usd: float, workers: int = 8) -> dict:
    """Ask Jev about each pair not yet answered, stopping once `budget_usd` is spent. A failed call is left unanswered."""
    from concurrent.futures import ThreadPoolExecutor

    from typesafe_sdk import Noul, TypeSafeClient, TypeSafeError
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    cache, spent, failed, done = load_cache(), 0.0, 0, 0
    jobs = [r for r in pr.itertuples() if (r.post_id, r.candidate) not in cache]

    def call(r):
        state = {"post": {"text": r.text, "author": r.handle}, "candidate": r.candidate, "party": r.party}
        res = client.system_one(state=state, questions={k: Noul(instructions=q, criteria=c) for k, (q, c) in QUESTIONS.items()}, model=config.JEV_MODEL)
        return {"post_id": r.post_id, "candidate": r.candidate, "version": VERSION, "model": res.model, "input_tokens": res.usage.input_tokens,
                "state_sha": hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16], **{k: a.noul for k, a in res.answers.items()}}

    with TypeSafeClient() as client, ThreadPoolExecutor(workers) as pool, config.open_jsonl(CACHE) as out:
        for start in range(0, len(jobs), workers * 4):
            if spent >= budget_usd:
                break
            for f in [pool.submit(call, j) for j in jobs[start:start + workers * 4]]:
                try:
                    rec = f.result()
                except TypeSafeError as e:
                    failed += 1
                    print("jev call failed:", type(e).__name__, str(e)[:200])
                    continue
                out.write(json.dumps(rec) + "\n")
                out.flush()
                spent += (rec["input_tokens"] or 0) * USD_PER_INPUT_TOKEN
                done += 1
    return {"asked": done, "failed": failed, "spent_usd": round(spent, 4), "already_answered": len(cache), "left": len(jobs) - done - failed}


def daily_scores(pr: pd.DataFrame, cache: dict | None = None) -> pd.DataFrame:
    """candidate, day (UTC), posts, plus, minus, net."""
    cache = load_cache() if cache is None else cache
    rows = []
    for r in pr.itertuples():
        a = cache.get((r.post_id, r.candidate))
        if a:
            rows.append({"candidate": r.candidate, "day": r.t_post.normalize(), "s": sign(a["about"], a["helps"], a["hurts"])})
    d = pd.DataFrame(rows)
    return d.groupby(["candidate", "day"]).agg(posts=("s", "size"), plus=("s", lambda s: int((s > 0).sum())), minus=("s", lambda s: int((s < 0).sum())),
                                              net=("s", "sum")).reset_index()


def signals(daily: pd.DataFrame, net: int = NET_SCORE, hold_days: int = HOLD_DAYS) -> pd.DataFrame:
    """candidate, entry (00:00 UTC of the day after the signal day), direction. One open position per candidate and direction."""
    out, open_until = [], {}
    for r in daily[daily.net.abs() >= net].sort_values("day").itertuples():
        d, entry = int(np.sign(r.net)), r.day + pd.Timedelta(days=1)
        if entry < open_until.get((r.candidate, d), pd.Timestamp("1970-01-01", tz="UTC")):
            continue
        open_until[(r.candidate, d)] = entry + pd.Timedelta(days=hold_days)
        out.append({"candidate": r.candidate, "signal_day": r.day, "entry": entry, "direction": d, "net": int(r.net), "posts": int(r.posts)})
    return pd.DataFrame(out)


# ---- the holding rule (README, "Wider pull") ---------------------------------------------------------------------
WINDOW_DAYS, HOLD_SCORE, USD = 28, 3, 100.0


def targets(daily: pd.DataFrame, mondays, value: str = "net", threshold: float = HOLD_SCORE) -> pd.DataFrame:
    """candidate, monday, target (+1 hold Yes, -1 hold No, 0 flat): the sign of `value` summed over the WINDOW_DAYS
    days before each Monday 00:00 UTC, when it reaches `threshold` either way."""
    rows = []
    for c, g in daily.groupby("candidate"):
        for m in mondays:
            s = g[(g.day >= m - pd.Timedelta(days=WINDOW_DAYS)) & (g.day < m)][value].sum()
            rows.append({"candidate": c, "monday": m, "score": float(s), "target": int(np.sign(s)) if abs(s) >= threshold else 0})
    return pd.DataFrame(rows)


def trade_targets(tg: pd.DataFrame, book_at, fee_rate: float, last_day) -> pd.DataFrame:
    """Follow the targets at recorded prices. `book_at(candidate, day)` -> (bids high->low, asks low->high) of the
    Yes token as [(price in 1/SCALE, shares)], or None. A position is changed only when the target changes and is
    sold on `last_day`. One row per completed round trip (or attempt that found no book)."""
    from . import book
    S, out = book.SCALE, []

    def ladders(c, day, side):            # (what we can buy from, what we can sell to) for Yes (+1) or No (-1)
        b = book_at(c, day)
        if not b or not b[0] or not b[1]:
            return None
        bids, asks = b
        return (asks, bids) if side > 0 else ([(S - p, s) for p, s in bids], [(S - p, s) for p, s in asks])

    for c, g in tg.sort_values("monday").groupby("candidate"):
        held = None                       # [side, shares, cost incl. fee, day opened]
        steps = [(r.monday, r.target) for r in g.itertuples()] + [(last_day, 0)]
        for day, target in steps:
            if held and target != held[0]:
                lad = ladders(c, day, held[0])
                sold, proceeds, w = book.fak_sell(lad[1], held[1]) if lad else (0.0, 0.0, 0.0)
                out.append({"candidate": c, "side": held[0], "opened": held[3], "closed": day, "spent": held[2],
                            "pnl": proceeds - book.fee(fee_rate, w) - held[2], "sold_all": bool(lad) and sold >= held[1] - 1e-6})
                held = None
            if target and not held and day != last_day:
                lad = ladders(c, day, target)
                if lad:
                    shares, cost, w = book.fak_buy(lad[0], USD, lad[0][0][0] + round(config.MAX_SLIP * S))
                    if shares > 0:
                        held = [target, shares, cost + book.fee(fee_rate, w), day]
    return pd.DataFrame(out)
