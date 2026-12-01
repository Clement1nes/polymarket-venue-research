"""Start from the market, not from the posts: which big, fast repricings could the X feed have caught?

The first Jev test went post -> market and found most posts were stale. This goes the other way. For every
narrative market alive while the X archive was recording, find each move of JUMP or more within WINDOW_MIN minutes
(1-minute displayed prices, CLOB prices-history), then ask of each one: did a post in the archive that matches
the market come before it, and by how long?
"""
import numpy as np
import pandas as pd
import requests

from . import xpull

JUMP, WINDOW_MIN, QUIET_MIN = 0.10, 5, 60


def minute_prices(token: str, start: int, end: int) -> pd.Series:
    r = requests.get("https://clob.polymarket.com/prices-history", params={"market": token, "startTs": start, "endTs": end, "fidelity": 1}, timeout=60)
    r.raise_for_status()
    h = [(x["t"], x["p"]) for x in r.json().get("history", []) if start <= x["t"] <= end]   # the endpoint appends later points: drop them
    return pd.Series([p for _, p in h], index=[t for t, _ in h], dtype=float)


def find_jumps(p: pd.Series) -> list[dict]:
    """Each move of JUMP or more between two prices at most WINDOW_MIN minutes apart; one per QUIET_MIN minutes.
    `t` is the last minute BEFORE the price left its old level, so everything at or before it is 'before the move'."""
    if len(p) < 3:
        return []
    t, v = p.index.to_numpy(), p.to_numpy()
    out, quiet_until = [], -1
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > WINDOW_MIN * 60:
            j += 1
        far = np.flatnonzero(np.abs(v[i] - v[j:i + 1]) >= JUMP - 1e-9)
        if len(far) and t[i] > quiet_until:
            k = j + int(far[-1])                                           # the LAST minute still at the old level
            out.append({"t": int(t[k]), "t_done": int(t[i]), "p_before": float(v[k]), "p_after": float(v[i])})
            quiet_until = t[i] + QUIET_MIN * 60
    return out


# ---- which archived posts are about a jump's market? words pick candidates, Jev judges --------------------------
import re

STOP = set("will the be by in of to a an and or on for at is are was before after than end next new from with win wins out as its his her "
           "this that not any more less least most between above below over under per vs us u s yes no first last have has been "
           "january february march april may june july august september october november december 2025 2026 2027 2028".split())
ABOUT = ("Does `post.text` report news about the subject of `market`?", {
    "true": "The post reports or discusses a development concerning the same people, organisations or event that the market's question is about.",
    "false": "The post is about something else, even if it shares a name or a word with the market's question."})


def words(text: str) -> set:
    return {w for w in re.findall(r"[a-z][a-z'\-]{2,}", text.lower()) if w not in STOP}


def candidates(question_words: set, rare: set, post_words: set) -> bool:
    """A post is worth asking Jev about when it shares two of the question's words, at least one of them rare."""
    common = question_words & post_words
    return len(common) >= 2 and bool(common & rare)


# ---- what did X say before each move? ---------------------------------------------------------------------------
MONTHS = set("January February March April May June July August September October November December".split())
GENERIC = set("Will The Next Yes No US U.S. Party Election Senate House Governor President Prime Minister Democratic Republican Democrats "
              "Republicans Secretary Fed Federal".split())


def query_terms(question: str, doc_freq: dict | None = None, k: int = 2) -> str:
    """The X search terms for a market: its proper nouns (capitalised words that are not generic), rarest first, at
    most `k`; a market with none falls back to its rarest ordinary words."""
    caps = [w.strip("'’.,?()") for w in re.findall(r"\b[A-Z][A-Za-z'’\-]+\b", question)]
    caps = [w for w in dict.fromkeys(caps) if w not in MONTHS and w not in GENERIC and len(w) > 2]
    pool = caps or sorted(words(question), key=len, reverse=True)
    if doc_freq:
        pool = sorted(pool, key=lambda w: doc_freq.get(w.lower(), 0))
    return " ".join(pool[:k])


def search_before(terms: str, since: int, until: int, get, slice_s: int = 360, min_faves: int = 30) -> list[dict]:
    """Posts matching `terms` in [since, until) that got at least `min_faves` likes. The window is asked for in
    slices of `slice_s` seconds, one page each: asked for whole, the API returns the newest posts and then only a
    sample of the most-liked older ones, which hides exactly the early posts this is looking for. `get` is
    xpull._get. The like count is hindsight; it is used only to find who posted, never to decide a trade."""
    out, seen = [], set()
    for a in range(since, until, slice_s):
        page = get(xpull.SEARCH_PATH, queryType="Latest", cursor="",
                   query=f"{terms} min_faves:{min_faves} -filter:replies since_time:{a} until_time:{min(a + slice_s, until)}").get("tweets") or []
        out += [t for t in page if t["id"] not in seen]
        seen |= {t["id"] for t in page}
    return out


# ---- Jev reads each post found against the market it might explain ------------------------------------------------
POST_QS = {
    "about": ABOUT,
    "yes_up": ("Does `post.text` report a development that makes a Yes answer to `market` more likely?", {
        "true": "The post reports something that has happened or been announced which pushes the market's question toward Yes.",
        "false": "It does not: the news points toward No, or it is neutral, old, opinion, or about something else."}),
    "yes_down": ("Does `post.text` report a development that makes a Yes answer to `market` less likely?", {
        "true": "The post reports something that has happened or been announced which pushes the market's question toward No.",
        "false": "It does not: the news points toward Yes, or it is neutral, old, opinion, or about something else."}),
    "new_event": ("Does `post.text` report that something has just happened?", {
        "true": "It states that a specific event took place or was announced, such as a result, a ruling, a resignation, a strike or a deal.",
        "false": "It is opinion, analysis, a forecast, a question, a joke, or a reminder of something scheduled for later."}),
}
# Stricter than yes_up/yes_down: the news that SETTLES the market, not news that merely leans its way (README, the
# source-race pilot: "Trump urges the board to rehire Huang" leaned; "board reinstates Huang" settled).
DECIDES = ("Does `post.text` report a development that settles `market` or makes its answer nearly certain?", {
    "true": "The post reports the decisive development itself, such as the announcement, result, race call, ruling or "
            "confirmation that answers the market's question.",
    "false": "It reports background, an earlier related development, a call for something to happen, reactions, price "
             "moves or speculation: news that makes one answer more likely without settling it."})


def direction(a: dict, yes: float = 0.7, no: float = 0.3) -> int:
    """+1: the post says Yes is now more likely, -1: less likely, 0: no view. Judgments from Jev, the decision here."""
    if a["about"] < yes:
        return 0
    if a["yes_up"] >= yes and a["yes_down"] <= no:
        return 1
    if a["yes_down"] >= yes and a["yes_up"] <= no:
        return -1
    return 0
