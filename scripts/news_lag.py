"""How long did Polymarket take to price decisive news? python scripts/news_lag.py run|report   (resumable)

Universe: every move already found by the jump scans (jumps_aug_nov: four news categories, 1 Aug-2 Nov;
jumps_real_nov3_11: 3-11 Nov, election night included) that was DECISIVE: 30-60 minutes later the price was at
90c+ (or 10c-) and the market then resolved that way. For each, from the recorded order book (the archive L2):

  t0           the first second the mid moved 5c within 10 s: the moment the market started reacting
  settle_s     seconds from t0 until the winning side's mid first reached 95c
  profit@d     taking everything offered for the winning side at 99c or less, d seconds after t0, after the taker
               fee, paid $1 a share at resolution (hindsight that the news decided it; see README)

No X here: t0 is when the BOOK started moving, so this measures how slowly the market finished pricing news it had
already started to react to, not how far the news led the market.
"""
import json
import sys

import numpy as np
import pandas as pd
import requests

from polybt import book, config, ladder, bookarchive

OUT = config.DATA / "news_lag.jsonl"
OFFSETS = (-10, 0.5, 1, 3, 6, 10, 30, 60, 120, 300)


def universe() -> pd.DataFrame:
    a = pd.read_parquet(config.DATA / "jumps_aug_nov.parquet").assign(src="aug_nov")
    b = pd.read_parquet(config.DATA / "jumps_real_nov3_11.parquet").rename(columns={"cat": "category"}).assign(src="nov3_11")
    j = pd.concat([a, b], ignore_index=True)
    up = j.p_after > j.p_before
    return j[(up & (j.p_later >= .9)) | (~up & (j.p_later <= .1))].assign(up=lambda x: x.p_after > x.p_before).reset_index(drop=True)


def resolutions(ids) -> dict:
    """market_id -> True (Yes won) / False (No won) / None (undecided). A market still open but priced at 98c+ or
    2c- today counts as decided that way (the list endpoint hides closed markets, so each is fetched by id)."""
    out = {}
    for i in map(str, ids):
        m = requests.get(f"https://gamma-api.polymarket.com/markets/{i}", timeout=60).json()
        p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        out[i] = (p[0] > .5) if p and max(p) >= (.99 if m.get("closed") else .98) else None
    return out


def one(j, yes_wins: bool) -> dict:
    grid = np.arange(j.t - 180, j.t_done + 900)
    l2 = book.load_l2(bookarchive.l2_paths(j.token_a, int(grid[0]) * 10**6, int(grid[-1] + 310) * 10**6))
    if not l2:
        return {"status": "no book"}
    mids = np.array([x if x is not None else np.nan for x in book.book_states(
        l2, (grid * 10**6).tolist(), view=lambda b, a: (max(b) + min(a)) / 2 / book.SCALE if b and a else np.nan)], dtype=float)
    mids = pd.Series(mids).ffill().to_numpy()
    t0 = ladder.first_shift(mids, grid)
    if t0 is None:
        return {"status": "no 5c move in the book"}
    win = mids if yes_wins else 1 - mids
    after = np.flatnonzero((grid >= t0) & (win >= .95))
    rec = {"status": "ok", "t0": t0, "settle_s": int(grid[after[0]] - t0) if len(after) else None,
           "win_mid_before": float(win[max(0, np.searchsorted(grid, t0) - 15)])}
    for r in ladder.ladder_take(j.token_a, float(j.fee_rate or 0), yes_wins, t0, offsets=OFFSETS):
        rec[f"profit@{r['offset_s']}"] = round(r["profit"], 2)
        rec[f"best@{r['offset_s']}"] = r["best"]
    return rec


def run():
    U = universe()
    done = {(r["market_id"], r["t"]) for r in config.read_jsonl(OUT)}
    res = resolutions(U.market_id.unique())
    print("decisive moves", len(U), "| markets", U.market_id.nunique(), "| resolved", sum(v is not None for v in res.values()), flush=True)
    with config.open_jsonl(OUT) as out:
        for j in U.itertuples():
            if (j.market_id, int(j.t)) in done:
                continue
            yes = res.get(str(j.market_id))
            base = {"market_id": j.market_id, "t": int(j.t), "question": j.question, "category": j.category, "src": j.src,
                    "volume": float(j.volume), "p_before": j.p_before, "p_later": j.p_later, "yes_won": yes}
            if yes is None:
                rec = {"status": "not resolved"}
            elif yes != j.up:
                rec = {"status": "resolved against the move"}
            else:
                try:
                    rec = one(j, yes)
                except bookarchive.ArchiveAuthError as e:
                    print("stopped:", e)
                    break
                except Exception as e:                                  # one bad file must not stop the run
                    rec = {"status": f"error {type(e).__name__}"}
            out.write(json.dumps({**base, **rec}, default=float) + "\n")
            out.flush()
            print(j.Index, base["question"][:60], rec.get("status"), rec.get("settle_s"), rec.get("profit@1"), flush=True)


def report():
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    print("moves", len(R), R.status.value_counts().to_dict())
    ok = R[R.status == "ok"].copy()
    # one row per news moment: an event's sibling markets moving in the same minute are one piece of news
    ok["cat"] = ok.category.fillna("other")
    print("\nseconds from the first 5c move until the winning side reached 95c:")
    print(ok.settle_s.describe(percentiles=[.1, .25, .5, .75, .9]).round(0).to_string())
    cols = [c for c in ok.columns if c.startswith("profit@")]
    t = pd.DataFrame({"moves with >$10 profit left": (ok[cols] > 10).sum(), "moves with >$100": (ok[cols] > 100).sum(),
                      "moves with >$1000": (ok[cols] > 1000).sum(), "median $": ok[cols].median(), "total $": ok[cols].sum()})
    print("\nprofit left for the winning side (everything at 99c or less, after fee), by seconds after the first move:")
    print(t.round(0).to_string())
    print("\nby category, profit 1 s / 10 s / 60 s after the first move:")
    print(ok.groupby("cat")[["profit@1", "profit@10", "profit@60"]].agg(["count", "median", "sum"]).round(0).to_string())
    print("\nlargest at 10 s:")
    print(ok.nlargest(15, "profit@10")[["question", "settle_s", "best@1", "profit@1", "profit@10", "profit@60"]].assign(question=lambda x: x.question.str[:60]).to_string(index=False))


{"run": run, "report": report}[sys.argv[1]]()
