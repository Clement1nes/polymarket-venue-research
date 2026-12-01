"""Load the archived X posts in the order they were posted.

The time of a post is read from its id (X ids are snowflakes: the top bits are the creation time in ms), not from
the scanner's clock, so a simulated order at "post + 6 s" is measured from when the post existed, however late the
scanner saw it. `seen_at` (the scanner's decision time) is kept to show what latency the live feed really achieved.
"""
import json
from pathlib import Path

import pandas as pd

from . import config

TWITTER_EPOCH_MS = 1288834974657
# Archived Jev answers worth carrying along (made at seen time by the live scanner, so they are point-in-time).
KEEP_NOULS = ("big_news", "new_moment", "one_off_event", "safety_politics", "playful", "promo")


def snowflake_ms(post_id: int) -> int:
    return (int(post_id) >> 22) + TWITTER_EPOCH_MS


def load_posts(files: list[Path] | None = None) -> pd.DataFrame:
    rows = {}
    for f in files or config.ARCHIVE_FILES:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line of a log that was being written
                nid = str(r.get("newsId", ""))
                item = (r.get("state") or {}).get("item") or {}
                if not nid.startswith("x:") or not nid[2:].isdigit() or not item.get("text"):
                    continue
                pid = int(nid[2:])
                if pid in rows:  # scored twice: keep the first sighting
                    continue
                author = item.get("author") or {}
                answers = r.get("answers") or {}
                rows[pid] = {
                    "post_id": pid,
                    "t_post": pd.Timestamp(snowflake_ms(pid), unit="ms", tz="UTC"),
                    "seen_at": pd.Timestamp(r["at"]),
                    "handle": author.get("handle"),
                    "author_name": author.get("name"),
                    "followers": author.get("followers"),
                    "text": item["text"],
                    "url": r.get("url"),
                    **{f"arch_{k}": (answers.get(k) or {}).get("noul") if isinstance(answers.get(k), dict) else None
                       for k in KEEP_NOULS},
                }
    df = pd.DataFrame(rows.values()).sort_values("t_post").reset_index(drop=True)
    df["seen_lag_s"] = (df["seen_at"] - df["t_post"]).dt.total_seconds()
    return df


if __name__ == "__main__":
    p = load_posts()
    print(f"{len(p)} posts, {p.handle.nunique()} authors, {p.t_post.min()} -> {p.t_post.max()}")
    lag = p.seen_lag_s[p.seen_lag_s.between(0, 600)]  # posts first seen live (older ones came from backfill)
    print(f"seen live within 10 min: {len(lag)} ({len(lag) / len(p):.0%}); post-to-scored lag s: "
          + ", ".join(f"p{q}={lag.quantile(q / 100):.1f}" for q in (10, 25, 50, 75, 90)))
    for s in config.LATENCIES_S:
        print(f"  scored within {s:>2}s of posting: {(lag <= s).mean():.1%}")
    print(p.groupby(p.t_post.dt.date).size().to_string())
