"""Rescore archived posts with Jev (TypeSafe System One) for Polymarket trading.

Jev supplies judgments; the trade decision is the truth table in signals.py. All wording sent to Jev lives here.
Changing any wording is a behaviour change: bump QUESTIONS_VERSION so cached answers are not mixed.

What Jev is shown for a post is only what existed when it was posted: its text, its author, and the questions of
markets that were open at that moment. No engagement counts (they are read seconds later), no prices, no outcome.

STATUS (2026-11-16): written from the SDK's types and the typesafe-ai skill; NOT yet probed against the live API.
The wording needs a probe on labelled posts before its answers are trusted (README, "What is not done").
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

from . import config

QUESTIONS_VERSION = "poly/v1"
USD_PER_INPUT_TOKEN = 0.042 / 1e6  # docs.typesafe.ai/go/models, read 2026-11-16; output tokens are free
CACHE = config.DATA / "jev_answers.jsonl"

# Score levels read on their own (skill: describe each level as a situation).
IMPACT_LEVELS = [
    "No change: the post is unrelated to the market, or repeats what was already known.",
    "Slight: related news that leaves the outcome about as uncertain as before.",
    "Moderate: a real development that shifts the odds but leaves the outcome open.",
    "Large: a major development that makes one outcome much more likely than before.",
    "Decisive: the outcome is now effectively certain.",
]
LARGE = 3  # index of "Large"

POST_QUESTIONS = {
    "reports_event": ("Does `post.text` report that something has just happened?", {
        "true": "It states that a specific event took place or was announced, such as a result, a vote, a ruling, a death, a resignation or a deal.",
        "false": "It is opinion, analysis, a forecast, a question, a joke, an advert, or a reminder of something scheduled for later."}),
    "stated_as_fact": ("Does `post.text` state its news as established fact?", {
        "true": "The event is reported as having happened, or is attributed to an official announcement or a named organisation's call.",
        "false": "The news is hedged: a rumour, unnamed sources, 'reportedly', 'expected to', or the author's own guess."}),
    "presented_as_new": ("Does `post.text` present its news as new?", {
        "true": "It reads as a first report, for example marked breaking or just in, or announcing something for the first time.",
        "false": "It follows up on, reacts to, or recaps a story the reader is assumed to know already."}),
    "reliable_author": ("Is `post.author` an account whose news reports can be relied on?", {
        "true": "A wire service, an established news organisation, one of their reporters, or the official account of the person or body the news is about.",
        "false": "A commentator, an aggregator of unverified claims, a parody or fan account, or an ordinary user."}),
    "satire": ("Is `post.text` a joke or satire?", {
        "true": "The post is written to amuse: a parody headline, an exaggeration, or a made-up story.",
        "false": "The post is meant to be taken literally."}),
}


def market_questions(q: str, event: str = "", a: str = "Yes", b: str = "No") -> dict:
    """The judgments about one candidate market. The market's question is written into each instruction (skill: put
    the item in its own question; the model does not see question ids).

    Yes/No markets keep the poly/v1 wording unchanged (so their cached answers stay valid). Markets whose outcomes
    are names (sports: two teams or players, or Over / Under) get the same five judgments worded around the first
    outcome; code still reads them under the ids yes / no, meaning outcome a / outcome b."""
    q = q.replace('"', "'")
    if a != "Yes":
        return _named_outcome_questions(q, event.replace('"', "'"), a.replace('"', "'"), b.replace('"', "'"))
    return {
        "about": (f'Is `post.text` about the subject of this prediction market: "{q}"?', {
            "true": "The post concerns the same person, organisation, contest or event that the market asks about.",
            "false": "The post is about something else, even if it shares a name or a word with the market."}),
        "yes": (f'Does the news in `post.text` make it more likely that this prediction market resolves Yes: "{q}"?', {
            "true": "What the post reports is new evidence for the Yes outcome.",
            "false": "The post reports evidence for No, or nothing that changes the odds either way."}),
        "no": (f'Does the news in `post.text` make it more likely that this prediction market resolves No: "{q}"?', {
            "true": "What the post reports is new evidence for the No outcome.",
            "false": "The post reports evidence for Yes, or nothing that changes the odds either way."}),
        "settled": (f'Does `post.text` report that the outcome of this prediction market is now decided: "{q}"?', {
            "true": "The post reports the final result or an official decision that answers the market's question.",
            "false": "The question is still open after this news, even if one outcome is now more likely."}),
        "impact": (f'How much does the news in `post.text` change the chance that this prediction market resolves Yes: "{q}"?',
                   IMPACT_LEVELS),
    }


def _named_outcome_questions(q: str, event: str, a: str, b: str) -> dict:
    """Sports wording (added 2026-11-16, first probed on the sports run). A person needs the fixture as well as the
    line ('Spread: Heat (-11.5)' means nothing without 'Heat vs. Kings'), so both are given."""
    market = f'"{q}"' + (f' in "{event}"' if event and event != q else "") + f', which resolves to either "{a}" or "{b}"'
    if a == "Over":
        market += " (Over if the combined score ends above the line, Under if below)"

    def likelier(x, other):
        return (f'Does the news in `post.text` make "{x}" more likely to be the result of this prediction market: {market}?', {
            "true": f'What the post reports is new evidence that the result will be "{x}".',
            "false": f'The post reports evidence for "{other}", or nothing that changes the odds either way.'})

    return {
        "about": (f"Is `post.text` about the subject of this prediction market: {market}?", {
            "true": "The post concerns the same game, team, player or contest that the market asks about.",
            "false": "The post is about something else, even if it shares a name or a word with the market."}),
        "yes": likelier(a, b),
        "no": likelier(b, a),
        "settled": (f"Does `post.text` report that the outcome of this prediction market is now decided: {market}?", {
            "true": "The post reports the final result or an official decision that settles the market.",
            "false": "The contest is still open after this news, even if one outcome is now more likely."}),
        "impact": (f'How much does the news in `post.text` change the chance that "{a}" is the result of this prediction market: {market}?',
                   IMPACT_LEVELS),
    }


def build_request(post, market_qs: list) -> tuple[dict, dict]:
    """(state, questions as plain {id: (instructions, criteria)}) for one post and its candidate markets.
    A candidate is its question (Yes/No market) or (question, event title, outcome a, outcome b)."""
    author = {"name": post.author_name, "handle": post.handle}
    if post.followers == post.followers and post.followers is not None:  # unknown stays absent: 0 would read as a fact
        author["followers"] = int(post.followers)
    state = {"post": {"text": post.text, "author": author}}
    questions = dict(POST_QUESTIONS)
    for i, q in enumerate(market_qs):
        spec = market_questions(q) if isinstance(q, str) else market_questions(*q)
        questions.update({f"m{i}_{k}": v for k, v in spec.items()})
    return state, questions


def _key(state, questions) -> str:
    blob = json.dumps([QUESTIONS_VERSION, config.JEV_MODEL, state, questions], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def load_cache() -> dict:
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines()) if r}


def score_posts(jobs: list, budget_usd: float, workers: int = 8) -> dict:
    """jobs: [(post row, [market ids], [market questions])]. Calls Jev for the jobs not yet cached, stopping once
    `budget_usd` is spent. A failed call is counted and left unscored: it is never read as an answer."""
    from typesafe_sdk import Noul, Score, TypeSafeClient, TypeSafeError  # only needed for live calls

    if not os.environ.get("TYPESAFE_API_KEY"):
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    cache, spent, failed, done = load_cache(), 0.0, 0, 0

    def to_sdk(spec):
        text, criteria = spec
        return Score(instructions=text, criteria=criteria) if isinstance(criteria, list) else Noul(instructions=text, criteria=criteria)

    def call(job):
        post, market_ids, market_qs = job
        state, questions = build_request(post, market_qs)
        key = _key(state, questions)
        if key in cache:
            return None
        res = client.system_one(state=state, questions={k: to_sdk(v) for k, v in questions.items()}, model=config.JEV_MODEL)
        return {"key": key, "post_id": int(post.post_id), "version": QUESTIONS_VERSION, "model": res.model,
                "market_ids": market_ids, "input_tokens": res.usage.input_tokens,
                "answers": {k: a.model_dump(mode="json", exclude={"legend"}) for k, a in res.answers.items()}}

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with TypeSafeClient() as client, ThreadPoolExecutor(workers) as pool, open(CACHE, "a", encoding="utf-8") as out:
        for start in range(0, len(jobs), workers * 4):
            if spent >= budget_usd:
                break
            futures = [pool.submit(call, j) for j in jobs[start:start + workers * 4]]
            for f in futures:
                try:
                    rec = f.result()
                except TypeSafeError as e:
                    failed += 1
                    print("jev call failed:", type(e).__name__, str(e)[:200])
                    continue
                if rec:
                    out.write(json.dumps(rec) + "\n")
                    spent += (rec["input_tokens"] or 0) * USD_PER_INPUT_TOKEN
                    done += 1
    return {"scored": done, "failed": failed, "spent_usd": round(spent, 4), "already_cached": len(cache)}
