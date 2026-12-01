"""Polymarket market metadata (Gamma API) and point-in-time matching of posts to markets.

Look-ahead rules for this module:
  - only fields that existed when the market was created are used for matching (question, event title, outcome
    names, token ids, fee schedule). Prices, resolution and status fields returned by Gamma are today's and are
    never read for a decision;
  - a market is a candidate for a post only if it had been created before the post and had not closed.
"""
import json
import math
import re
import time
from collections import Counter, defaultdict

import pandas as pd
import requests

from . import config

GAMMA = "https://gamma-api.polymarket.com/markets"
UNIVERSE = config.DATA / "markets.parquet"

STOP = set("""a an the and or of to in on at by for from with will be is are was were has have had do does did not no yes
before after above below over under between than this that these those it its as if any which who whom what when where
how more most less least new next first last end year month week day today market win wins won lose out up down vs
january february march april may june july august september october november december 2025 2026 2027 2028 2029
us u s say says said just breaking via amp https http co t rt""".split())


def fetch_universe(start: str, end: str, min_volume: float = config.UNIVERSE_MIN_VOLUME) -> pd.DataFrame:
    """Every market that could have traded between `start` and `end` (ISO dates), open or since closed."""
    out = {}
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    # scheduled end dates run early or late against the real close, hence the 30-day margin
    spans = [(c, pd.Timestamp(start) - pd.Timedelta(days=30), pd.Timestamp("2040-01-01")) for c in ("true", "false")]
    while spans:
        closed, lo, hi = spans.pop()
        offset = 0
        while True:
            if offset >= 2000:  # Gamma refuses offsets past ~2000: halve the end-date span and start both halves again
                mid = lo + (hi - lo) / 2
                spans += [(closed, lo, mid), (closed, mid, hi)]
                break
            for attempt in range(5):  # Gamma drops a connection now and then over the ~700 requests
                try:
                    r = requests.get(GAMMA, timeout=60, params={
                        "closed": closed, "limit": 100, "offset": offset, "volume_num_min": min_volume,
                        "start_date_max": f"{end}T00:00:00Z", "end_date_min": iso(lo), "end_date_max": iso(hi),
                    })
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            page = r.json()
            for m in page:
                tokens, outcomes = json.loads(m.get("clobTokenIds") or "[]"), json.loads(m.get("outcomes") or "[]")
                if len(tokens) != 2 or not m.get("enableOrderBook"):
                    continue
                ev = (m.get("events") or [{}])[0]
                fee = m.get("feeSchedule") or {}
                out[m["id"]] = {
                    "market_id": m["id"], "condition_id": m["conditionId"], "question": m["question"],
                    "event_id": ev.get("id"), "event_title": ev.get("title") or "", "slug": m.get("slug"),
                    "outcome_a": outcomes[0], "outcome_b": outcomes[1], "token_a": tokens[0], "token_b": tokens[1],
                    "created_at": pd.Timestamp(m.get("startDate") or m["createdAt"]),
                    # closedTime is hindsight, used only to drop markets that were already closed at post time
                    "closed_at": pd.Timestamp(m["closedTime"].replace(" ", "T").replace("+00", "+00:00"))
                    if m.get("closedTime") else pd.NaT,
                    "fee_type": m.get("feeType") or "none",
                    "fee_rate": float(fee["rate"]) if m.get("feesEnabled") and "rate" in fee
                    else (0.0 if m.get("feesEnabled") is False else config.FEE_RATE_FALLBACK),
                    "min_size": float(m.get("orderMinSize") or 0), "neg_risk": bool(m.get("negRisk")),
                    "volume_hindsight": float(m.get("volumeNum") or 0),
                }
            if len(page) < 100:
                break
            offset += 100
    df = pd.DataFrame(out.values())
    for c in ("created_at", "closed_at"):
        df[c] = pd.to_datetime(df[c], utc=True)
    config.DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(UNIVERSE)
    return df


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'’.-]*[a-z0-9]|[a-z0-9]", text.lower()) if w not in STOP and len(w) > 1]


class Matcher:
    """Finds the markets a post could be about by the words they share, rarest words counting most.

    This only proposes candidates. Whether a post really bears on a market, and which way, is Jev's judgment (or,
    for the keyword baseline, a crude rule); it is never inferred from this score alone.
    """

    def __init__(self, markets: pd.DataFrame):
        self.m = markets.reset_index(drop=True)
        self.docs = [set(tokens(f"{q} {e}")) for q, e in zip(self.m.question, self.m.event_title)]
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}
        self.index = defaultdict(list)
        for i, d in enumerate(self.docs):
            for w in d:
                self.index[w].append(i)
        self.created = [t.value for t in self.m.created_at]  # ns since epoch
        self.closed = [float("inf") if pd.isna(t) else t.value for t in self.m.closed_at]  # still open: never closed

    def candidates(self, text: str, t: pd.Timestamp, k: int = config.MAX_CANDIDATES, min_share: float = 0.5):
        """Markets live at `t` whose distinctive words mostly appear in the post: [(row index, score)], best first."""
        t64 = t.value
        words = set(tokens(text))
        hits = defaultdict(float)
        for w in words:
            for i in self.index.get(w, ()):
                hits[i] += self.idf[w]
        scored = []
        for i, s in hits.items():
            if self.created[i] > t64 or self.closed[i] <= t64:
                continue
            share = s / sum(self.idf[w] for w in self.docs[i])
            if share >= min_share:
                scored.append((i, share))
        # ties broken by row order: set iteration differs between Python runs, and the Jev cache key and the top-k
        # cut both depend on this order
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]


def load_universe() -> pd.DataFrame:
    return pd.read_parquet(UNIVERSE)


if __name__ == "__main__":
    import sys
    df = fetch_universe(sys.argv[1], sys.argv[2])
    print(len(df), "markets;", df.fee_type.value_counts().to_dict())
