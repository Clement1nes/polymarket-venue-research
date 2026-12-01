"""Every setting of the backtest. Fixed BEFORE any P&L was looked at (2026-11-16): changing one after
seeing results is a new experiment and must be reported as such (README, "Pre-registration")."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("POLYBT_DATA", ROOT / "data"))

# X archive: a live scanner's decision logs (one JSON object per scored post). Later files win on duplicates.
ARCHIVE_FILES = [Path(p) for p in os.environ.get(
    "POLYBT_ARCHIVE", str(ROOT / "data" / "archive" / "decisions.jsonl")).split(os.pathsep)]

LATENCIES_S = (1, 3, 6, 10, 20, 30, 60)      # post creation -> order reaches the matching engine
HORIZONS_S = (30, 300, 1800, 3600)           # entry -> exit
SIZES_USD = (100, 500, 2000, 10000)          # requested notional per order (capacity sweep)
PRIMARY = {"latency_s": 6, "horizon_s": 300, "size_usd": 500}   # the one pre-registered test; the rest is exploratory

MAX_SLIP = 0.03          # FAK limit = best ask seen at post time + this (never chase further)
MIN_EDGE = 0.02          # and never pay more than estimated fair value - this
# No order is sent when the book at post time is wider than this, or has no bid. Added 2026-11-16 AFTER the first
# keyword-baseline run and BEFORE any Jev trade was simulated: that run sent orders into books like 0.07 bid /
# 0.97 ask and lost 90% on them, which no trader would do. It applies to every strategy and to the random baseline
# alike. reports/keyword_no_spread_guard.md keeps the run without it.
MAX_SPREAD = 0.05
COOLDOWN_S = 3600        # one signal per market and direction per hour (later posts on the same story are not new)
EXTRA_MATCH_DELAY_S = {"sports_fees": 3.0}   # Polymarket holds marketable orders on sports markets (1-3 s, per market); worst case

# Jev (TypeSafe). jev-1.14.0 was released 2026-10-14, before the first archived post (2026-11-03), so the model
# cannot know how any archived story ended. Pin it: an alias would silently move to a model trained later.
JEV_MODEL = "jev-1.14.0"
NOUL_YES, NOUL_NO = 0.7, 0.3                 # TypeSafe's suggested starting thresholds, not tuned
MAX_CANDIDATES = 6                           # markets offered to Jev per post

# Market universe (Gamma). Lifetime volume is known only with hindsight, so the floor is kept low: it trims dead
# markets, it does not pick winners. Whether a market was tradable at a moment is decided by its order book.
UNIVERSE_MIN_VOLUME = 10_000

# Fallback taker fee rates (docs.polymarket.com/trading/fees, read 2026-11-16) when a market carries no feeSchedule.
# fee = shares * rate * p * (1 - p), takers only, on entry and on exit.
FEE_RATE_FALLBACK = 0.05


def read_jsonl(path) -> list:
    """Records of a progress file. A run stopped mid-write leaves a torn last line (and the next run's first record
    glued to it): such lines are skipped, so the work they held is simply done again."""
    import json
    out = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def open_jsonl(path):
    """Open a progress file for appending, starting on a fresh line even if the last write was cut short."""
    p = Path(path)
    torn = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    f = open(p, "a", encoding="utf-8")
    if torn:
        f.write("\n")
    return f
