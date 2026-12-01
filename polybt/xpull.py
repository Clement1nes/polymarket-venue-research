"""Pull the posts of chosen X accounts over a time window from a paid third-party posts API (POSTS_API_URL).

Cost: $0.15 per 1,000 posts returned, 15 credits minimum per request, $1 = 100,000 credits (the provider's price list,
read 2026-11-16). Every pull has a hard budget and stops when it is reached. Needs POSTS_API_KEY.

The time of a post is taken from its id, as for the archive, so the provider's own clock or delay does not matter.
What a pull cannot tell us is how fast a LIVE feed would have delivered each post: that latency is added by the
backtest (1 s, 3 s, 6 s ...), it is not measured here.
"""
import json
import os
import time

import pandas as pd
import requests

from . import archive, config

API = os.environ.get("POSTS_API_URL", "")
USD_PER_POST = 0.00015
SEARCH_PATH = os.environ.get("POSTS_API_SEARCH_PATH", "/search")
MIN_GAP_S = float(os.environ.get("XPULL_MIN_GAP_S", 5.2))   # free-tier keys: one request every 5 s; paid credit allows faster
STORE = config.DATA / "xposts.jsonl"
STATE = config.DATA / "xpull_state.json"


_last_call = 0.0


def _get(path: str, **params) -> dict:
    """One API call. Free-tier keys are held to one request every 5 s, and the API reports that (and other failures)
    as a body with an `error` field: such a body is retried or raised, never read as 'no posts'."""
    global _last_call
    for attempt in range(6):
        time.sleep(max(0.0, MIN_GAP_S - (time.monotonic() - _last_call)))
        try:
            r = requests.get(API + path, params=params, headers={os.environ.get("POSTS_API_KEY_HEADER", "Authorization"): os.environ["POSTS_API_KEY"]}, timeout=60)
        except (requests.ConnectionError, requests.Timeout):   # dropped, unresolvable or stalled: wait and ask again
            _last_call = time.monotonic()
            time.sleep(MIN_GAP_S * (attempt + 1))
            continue
        _last_call = time.monotonic()
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.ok and not body.get("error"):
            return body
        if r.status_code not in (429, 503) and "Too Many Requests" not in str(body.get("error")):
            raise RuntimeError(f"posts API {r.status_code}: {str(body or r.text)[:300]}")
        time.sleep(max(MIN_GAP_S, 2.0) * (attempt + 1))         # 503 is "retry in a few seconds, not charged"
    raise RuntimeError("posts API: still rate-limited after 6 tries")


def balance_usd() -> float:
    info = _get("/oapi/my/info")  # paid credits plus bonus credits; $1 = 100,000 credits
    return (info.get("recharge_credits", 0) + info.get("total_bonus_credits", 0)) / 100_000


def to_row(t: dict) -> dict:
    """One API tweet as a stored row. A quoted post's text is appended the way the live scanner does it."""
    quoted = t.get("quoted_tweet") or {}
    text = t.get("text") or ""
    if quoted.get("text"):
        text += f" [quoting @{(quoted.get('author') or {}).get('userName', 'a post')}: {quoted['text'][:400]}]"
    author = t.get("author") or {}
    return {"post_id": int(t["id"]), "handle": "@" + author.get("userName", ""), "author_name": author.get("name"),
            "followers": author.get("followers"), "text": text, "is_reply": bool(t.get("isReply")),
            "is_retweet": bool(t.get("retweeted_tweet")), "url": t.get("url")}


def pull(handles: list[str], start: pd.Timestamp, end: pd.Timestamp, budget_usd: float, match: str = "", workers: int = 1) -> dict:
    """Append every post of each handle in [start, end) to data/xposts.jsonl, newest first, walking back in time.
    `match` narrows it with X search terms (e.g. '(Newsom OR Ossoff)'): only posts matching them are returned and paid for.
    How far back each account has been walked is saved after every page, so a pull that stopped on its budget
    resumes where it stopped and a finished account is never paid for again. `workers` accounts are walked at once;
    the stored posts and the saved progress are written under one lock."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    have = {json.loads(l)["post_id"] for l in STORE.read_text(encoding="utf-8").splitlines() if l.strip()} if STORE.exists() else set()
    spent, added, lock = [0.0], {}, threading.Lock()
    STORE.parent.mkdir(parents=True, exist_ok=True)
    with open(STORE, "a", encoding="utf-8") as out:
        def walk(h):
            h = h.lstrip("@")
            key, added[h] = f"{h}|{int(start.timestamp())}|{int(end.timestamp())}" + (f"|{match}" if match else ""), 0
            st = state.get(key, {"until": int(end.timestamp()), "done": False})
            while not st["done"] and spent[0] < budget_usd:
                page = _get(SEARCH_PATH, queryType="Latest", cursor="",
                            query=f"from:{h} {match} since_time:{int(start.timestamp())} until_time:{st['until']}".replace("  ", " ")).get("tweets") or []
                rows = [to_row(t) for t in page]
                # next page ends at the oldest post seen, +1 s in case the bound is exclusive (so that post comes back
                # once more); a page that reaches no further back means the window is exhausted
                oldest = min((archive.snowflake_ms(r["post_id"]) // 1000 + 1 for r in rows), default=st["until"])
                st = {"until": oldest, "done": not rows or oldest >= st["until"]}
                with lock:
                    spent[0] += max(1, len(page)) * USD_PER_POST
                    for r in rows:
                        if r["post_id"] not in have:
                            out.write(json.dumps(r) + "\n")
                            have.add(r["post_id"])
                            added[h] += 1
                    state[key] = st
                    out.flush()
                    STATE.write_text(json.dumps(state))
        with ThreadPoolExecutor(max(1, workers)) as pool:
            list(pool.map(walk, handles))
    return {"spent_usd": round(spent[0], 4), "added": added, "stopped_on_budget": spent[0] >= budget_usd}


def load() -> pd.DataFrame:
    """Stored posts in posting order, in the columns archive.load_posts() gives (retweets dropped: a retweet's id
    carries the time of the retweet, and its news is as old as the post it repeats)."""
    df = pd.DataFrame([json.loads(l) for l in STORE.read_text(encoding="utf-8").splitlines() if l.strip()])
    df = df.drop_duplicates("post_id")
    df = df[~df.is_retweet & (df.text.str.len() > 0)]
    df["t_post"] = pd.to_datetime(df.post_id.map(archive.snowflake_ms), unit="ms", utc=True)
    df["seen_at"], df["seen_lag_s"] = pd.NaT, float("nan")
    return df.sort_values("t_post").reset_index(drop=True)
