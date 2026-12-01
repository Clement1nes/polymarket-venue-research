"""Jev as a reader: do a market's rules say something its title does not, and is that mispriced?

People trade titles; markets settle on rules. Jev reads both and makes two judgments per market (judgments from
Jev, the decision in code):

  harder   the rules make Yes harder to reach than the title alone suggests
  easier   the rules make Yes easier to reach than the title alone suggests

  harder >= 0.7 and easier <= 0.3  ->  "yes_harder": if traders follow the title, Yes is overpriced: buy No
  easier >= 0.7 and harder <= 0.3  ->  "yes_easier": buy Yes
  anything else                    ->  no view

The trade is tested on books already recorded: the offers at 00:00 UTC of the market's last day, taker fee paid,
held to settlement, against the same purchase in the markets Jev had no view on. jev-1.14.0 was released before
any of these markets settled and is shown only the title and the rules, never a price or an outcome.
"""
import hashlib
import json
import os

import pandas as pd
import requests

from . import config

VERSION = "rules/v1"
CACHE = config.DATA / "jev_rules.jsonl"
USD_PER_INPUT_TOKEN = 0.042 / 1e6
MAX_RULES_CHARS = 6000

QUESTIONS = {
    "harder": ("Do `rules` make it harder for this market to resolve Yes than `title` alone suggests?", {
        "true": "The rules add a requirement, a narrower definition, a named source that must confirm it, or an earlier cut-off, so that "
                "something a reader of the title would count as Yes would resolve No.",
        "false": "The rules ask for what the title says, or only spell out details a reader of the title would already assume."}),
    "easier": ("Do `rules` make it easier for this market to resolve Yes than `title` alone suggests?", {
        "true": "The rules count more than the title seems to: a broader definition, a looser threshold, a later cut-off, or extra ways "
                "to qualify, so that something a reader of the title would count as No would resolve Yes.",
        "false": "The rules ask for what the title says, or only spell out details a reader of the title would already assume."}),
}


def texts(market_ids) -> pd.DataFrame:
    """Title and rules of each market from Gamma (cached in data/market_texts.parquet)."""
    path = config.DATA / "market_texts.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["market_id", "title", "rules"])
    todo = [str(i) for i in market_ids if str(i) not in set(have.market_id)]
    rows = []
    for i in range(0, len(todo), 50):
        r = requests.get("https://gamma-api.polymarket.com/markets", timeout=60,
                         params=[("closed", "true"), ("limit", 100)] + [("id", x) for x in todo[i:i + 50]])
        r.raise_for_status()
        rows += [{"market_id": str(m["id"]), "title": m["question"], "rules": m.get("description") or ""} for m in r.json()]
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        have.to_parquet(path)
    return have[have.market_id.isin([str(i) for i in market_ids])]


def view(harder: float, easier: float) -> str:
    if harder >= config.NOUL_YES and easier <= config.NOUL_NO:
        return "yes_harder"
    if easier >= config.NOUL_YES and harder <= config.NOUL_NO:
        return "yes_easier"
    return "none"


def load_cache() -> dict:
    return {r["market_id"]: r for r in config.read_jsonl(CACHE) if r.get("version") == VERSION}


def score(t: pd.DataFrame, budget_usd: float, workers: int = 8) -> dict:
    """Ask Jev about each market not yet answered, stopping once `budget_usd` is spent. A failed call is counted and
    left unanswered: it is never read as an answer."""
    from concurrent.futures import ThreadPoolExecutor

    from typesafe_sdk import Noul, TypeSafeClient, TypeSafeError
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    cache, spent, failed, done = load_cache(), 0.0, 0, 0
    jobs = [r for r in t.itertuples() if r.market_id not in cache and r.rules.strip()]

    def call(r):
        state = {"title": r.title, "rules": r.rules[:MAX_RULES_CHARS]}
        res = client.system_one(state=state, questions={k: Noul(instructions=q, criteria=c) for k, (q, c) in QUESTIONS.items()},
                                model=config.JEV_MODEL)
        return {"market_id": r.market_id, "version": VERSION, "model": res.model, "input_tokens": res.usage.input_tokens,
                "state_sha": hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16],
                **{k: a.noul for k, a in res.answers.items()}}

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
