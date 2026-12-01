"""A news guard for a market maker: does Jev's reading of a post say that a market is about to move, and which
accounts say it first?        python scripts/news_guard.py prices|table|auc|sim

The rules are in README.md, "A news guard for resting quotes", written before any price was fetched for it.
  prices   one-minute displayed prices of every market Jev was asked about (free)      -> data/guard_prices/
  table    one row per post and candidate market: Jev's answers, the account, what the price had done in the ten
           minutes before the post and whether it stood 3c or more away ten minutes after   -> data/guard_table.parquet
  auc      models fitted on 30 Oct-5 Nov, scored on 6-9 Nov and on 10-16 Nov
  sim      the passive maker of `polybt/maker.py` on the 100 politics markets of 6-9 Nov, with and without the guard
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from polybt import arb, config, jumps, maker, markets

START, TEST_A, TEST_B, END = (int(pd.Timestamp(d, tz="UTC").timestamp()) for d in ("2026-10-30", "2026-11-06", "2026-11-10", "2026-11-17"))
MOVE, AHEAD_S, BEHIND_S, LOW, HIGH, TOP = 0.03, 600, 600, 0.05, 0.95, 0.05
DIR, TABLE = config.DATA / "guard_prices", config.DATA / "guard_table.parquet"
JEV, PRICE = ["about", "new_event", "gap", "top"], ["pre", "vol", "dist"]
MODELS = {"Jev: about the market": ["about"], "Jev: all four answers": JEV, "Jev + account": JEV + ["handle"], "price only": PRICE, "Jev + account + price": JEV + ["handle"] + PRICE}


def judged() -> pd.DataFrame:
    J = pd.DataFrame([{"post_id": r["post_id"], "t": r["t_ms"] / 1000, "handle": r["handle"], "new_event": r["new_event"], **m}
                      for r in config.read_jsonl(config.DATA / "headline_judged.jsonl") for m in r["markets"]])
    return J.assign(market_id=J.market_id.astype(str))


def prices():
    DIR.mkdir(exist_ok=True)
    u = markets.load_universe().assign(market_id=lambda d: d.market_id.astype(str)).set_index("market_id").token_a
    todo = [m for m in judged().market_id.unique() if m in u.index and not (DIR / f"{m}.parquet").exists()]
    print("markets to fetch", len(todo), flush=True)

    def one(m):
        parts = []
        for a in range(START - 3600, END + 1200, 4 * 86400):
            for attempt in range(5):
                try:
                    parts.append(jumps.minute_prices(u[m], a, min(a + 4 * 86400, END + 1200)))
                    break
                except Exception:                                # noqa: BLE001  the endpoint drops a request now and then
                    if attempt == 4:
                        return print("gave up on", m, flush=True)
        p = pd.concat(parts)
        pd.DataFrame({"t": p.index.to_numpy(), "p": p.to_numpy()}).drop_duplicates("t").to_parquet(DIR / f"{m}.parquet")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, todo))
    print("done", flush=True)


def around(pt: np.ndarray, pv: np.ndarray, t: float):
    """From one market's minute prices and a post's time: the price at the post, how far it had moved in the ten
    minutes before, its noise over the hour before, and where it stood ten minutes after. None if there is no
    displayed price within five minutes before the post or none within five minutes of the ten-minute mark."""
    i, j = np.searchsorted(pt, t, side="right") - 1, np.searchsorted(pt, t + AHEAD_S, side="right") - 1
    if i < 0 or t - pt[i] > 300 or j <= i or t + AHEAD_S - pt[j] > 300:
        return None
    k, h = max(np.searchsorted(pt, t - BEHIND_S, side="right") - 1, 0), np.searchsorted(pt, t - 3600, side="left")
    hour = np.diff(pv[h:i + 1])
    return {"p0": float(pv[i]), "pre": float(abs(pv[i] - pv[k])), "vol": float(hour.std()) if len(hour) > 5 else 0.0, "move": float(pv[j] - pv[i])}


def table():
    rows = []
    for m, g in judged().groupby("market_id"):
        path = DIR / f"{m}.parquet"
        if not path.exists():
            continue
        p = pd.read_parquet(path)
        pt, pv = p.t.to_numpy(), p.p.to_numpy()
        for r in g.itertuples():
            a = around(pt, pv, r.t) if len(pt) else None
            if a and LOW <= a["p0"] <= HIGH:
                rows.append({"post_id": r.post_id, "t": r.t, "handle": r.handle, "market_id": m, "about": r.about, "new_event": r.new_event, "yes_up": r.yes_up, "yes_down": r.yes_down, **a})
    T = pd.DataFrame(rows)
    T = T.assign(moved=T.move.abs() >= MOVE - 1e-9, gap=(T.yes_up - T.yes_down).abs(), top=T[["yes_up", "yes_down"]].max(axis=1), dist=(T.p0 - .5).abs(),
                 part=np.where(T.t < TEST_A, "train", np.where(T.t < TEST_B, "test A", "test B")))
    T.to_parquet(TABLE)
    print("pairs with a price", len(T), "of", len(judged()), "|", T.groupby("part").agg(pairs=("moved", "size"), markets=("market_id", "nunique"), moved=("moved", "mean")).round(4).to_dict("index"))


def fit(train: pd.DataFrame, cols: list):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [c for c in cols if c != "handle"]
    pre = ColumnTransformer([("n", StandardScaler(), num)] + ([("h", OneHotEncoder(handle_unknown="ignore"), ["handle"])] if "handle" in cols else []))
    return make_pipeline(pre, LogisticRegression(max_iter=2000)).fit(train[cols], train.moved)


def auc():
    from sklearn.metrics import roc_auc_score
    pd.set_option("display.width", 250)
    T = pd.read_parquet(TABLE)
    train, rows, score = T[T.part == "train"], [], {}
    print(f"pairs {len(T):,} | a move is the price standing {MOVE * 100:.0f}c or more away ten minutes after the post | base rate: " + ", ".join(f"{k} {v:.2%} of {n:,}" for k, v, n in ((k, g.moved.mean(), len(g)) for k, g in T.groupby("part"))))
    for name, cols in MODELS.items():
        m = fit(train, cols)
        cut = np.quantile(m.predict_proba(train[cols])[:, 1], 1 - TOP)            # the threshold is fixed on the training days
        score[name] = pd.Series(m.predict_proba(T[cols])[:, 1], index=T.index)
        for part in ("test A", "test B"):
            g, s = T[T.part == part], score[name][T.part == part]
            mk = g.market_id.to_numpy()
            ids = np.unique(mk)
            boot = []
            for i in range(300):                                                      # resample markets, not pairs: one story hits many posts
                pick = np.random.default_rng(i).choice(ids, len(ids))
                idx = np.concatenate([np.flatnonzero(mk == x) for x in pick])
                if g.moved.to_numpy()[idx].any():
                    boot.append(roc_auc_score(g.moved.to_numpy()[idx], s.to_numpy()[idx]))
            flag = s >= cut
            rows.append({"model": name, "scored on": part, "AUC": roc_auc_score(g.moved, s), "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "flagged": int(flag.sum()),
                         "share flagged": flag.mean(), "moved when flagged": g.moved[flag].mean() if flag.any() else np.nan, "lift over base": g.moved[flag].mean() / g.moved.mean() if flag.any() else np.nan,
                         "moves caught": g.moved[flag].sum() / max(g.moved.sum(), 1)})
    print("\nfitted on 30 Oct-5 Nov; flagged = score in the top 5% of the training days:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for part in ("test A", "test B"):                                                # does Jev add to what the price already says?
        g = T[T.part == part]
        mk, ids, y = g.market_id.to_numpy(), g.market_id.unique(), g.moved.to_numpy()
        a, b = score["Jev + account + price"][g.index].to_numpy(), score["price only"][g.index].to_numpy()
        d = []
        for i in range(300):
            idx = np.concatenate([np.flatnonzero(mk == x) for x in np.random.default_rng(i).choice(ids, len(ids))])
            if y[idx].any():
                d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
        print(f"{part}: AUC of Jev + account + price minus price only: {roc_auc_score(y, a) - roc_auc_score(y, b):+.3f} (95% {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")
    test = T[T.part != "train"]
    f = test[(test.about >= .7) & (test.new_event >= .7)]
    acc = f.groupby("handle").agg(flagged=("moved", "size"), moved=("moved", "mean"), late=("pre", lambda s: (s >= MOVE - 1e-9).mean()))
    acc["first"] = f[f.moved & (f.pre < MOVE - 1e-9)].groupby("handle").size().reindex(acc.index, fill_value=0)
    acc["all pairs moved"] = test.groupby("handle").moved.mean()
    print(f"\naccounts on the test days, posts Jev called news about the market (about and just-happened 0.7+): {len(f):,} pairs, {f.moved.mean():.2%} followed by a move (all test pairs {test.moved.mean():.2%})")
    print("moved = share followed by a move; late = share where the price had already moved 3c in the ten minutes before; first = moves it flagged before the price had moved")
    print(acc.sort_values("flagged", ascending=False).round(3).to_string())
    d = f[f.moved & (f.top >= .7)]
    print(f"\ndirection, where Jev named one (0.7+) and the price moved: right {(np.sign(d.move) == np.where(d.yes_up > d.yes_down, 1, -1)).mean():.0%} of {len(d)}")


def sim(which: str = "cached"):
    """Passive maker, plain, with the guard (no quotes from 1 s to 10 min after a flagged post), and with the same
    number of seconds blanked at random as a control. `cached`: the 100 politics markets of 6-9 Nov whose books
    were on file (test A). `flagged`: 150 market-days drawn at random (seed 7) from those of both test sets on
    which a flagged post fell, which is where a guard can show anything."""
    T = pd.read_parquet(TABLE)
    cols = MODELS["Jev + account + price"]
    m = fit(T[T.part == "train"], cols)
    cut = np.quantile(m.predict_proba(T[T.part == "train"][cols])[:, 1], 1 - TOP)
    A = T[T.part != "train"] if which == "flagged" else T[T.part == "test A"]
    A = A[m.predict_proba(A[cols])[:, 1] >= cut].assign(day=lambda d: pd.to_datetime(d.t, unit="s").dt.strftime("%Y-%m-%d"))
    u = markets.load_universe().assign(market_id=lambda d: d.market_id.astype(str)).set_index("market_id")
    if which == "flagged":
        pairs = A[A.market_id.isin(u.index)][["day", "market_id"]].drop_duplicates().sample(frac=1, random_state=7).head(150).itertuples(index=False)
    else:
        done = pd.read_parquet(config.DATA / "maker_politics_nov6_9.parquet")
        pairs = [(d, str(x)) for d in sorted(done.day.unique()) for x in done[done.day == d].market_id.unique()]
    path, rows = config.DATA / f"guard_sim_{which}.parquet", []
    for day, mid in pairs:
        t0 = int(pd.Timestamp(day, tz="UTC").timestamp())
        grid = np.arange(t0, t0 + 86400) * 10**6
        top, r = arb.tops(u.token_a[mid], grid), u.loc[mid]
        if top is None:
            continue
        tape = maker.tape(r.token_a, r.token_b, day)
        block = np.zeros(86400, bool)
        for t in A[(A.market_id == mid) & (A.t >= t0) & (A.t < t0 + 86400)].t:
            block[int(t - t0) + 1:int(t - t0) + AHEAD_S] = True
        rand = np.zeros(86400, bool)
        rng = np.random.default_rng(int(mid) + t0)
        for _ in range(int(round(block.sum() / (AHEAD_S - 1)))):
            k = int(rng.integers(0, 86400 - AHEAD_S))
            rand[k:k + AHEAD_S - 1] = True
        for name, mask in (("plain", None), ("guard", block), ("random blanks", rand)):
            tp = top.copy()
            if mask is not None:
                tp[:, mask] = np.nan                             # no book as far as the maker is concerned: both orders are pulled
            res = maker.simulate(tp, grid, tape, float(r.fee_rate or 0), 0.25)
            rows.append({"day": day, "market_id": mid, "variant": name, "flagged_s": int(block.sum()), **{k: res[k] for k in ("fills", "volume_usd", "pnl_mid", "pnl_dumped", "rebate")}})
        pd.DataFrame(rows).to_parquet(path)
        print(day, mid, "flagged seconds", int(block.sum()), flush=True)
    sim_report(which)


def sim_report(which: str = "cached"):
    R = pd.read_parquet(config.DATA / f"guard_sim_{which}.parquet")
    hit = R[R.flagged_s > 0]
    print(f"market-days {R.groupby(['day', 'market_id']).ngroups} | with a flagged post {hit.groupby(['day', 'market_id']).ngroups} | flagged minutes {hit[hit.variant == 'plain'].flagged_s.sum() / 60:,.0f}")
    print(R.groupby("variant").agg(fills=("fills", "sum"), volume=("volume_usd", "sum"), pnl_mid=("pnl_mid", "sum"), pnl_dumped=("pnl_dumped", "sum"), rebate=("rebate", "sum")).round(0).to_string())
    W = R.pivot_table(index=["day", "market_id"], columns="variant", values="pnl_dumped")
    for name in ("guard", "random blanks"):
        d = (W[name] - W["plain"]).to_numpy()
        boot = [d[np.random.default_rng(i).integers(0, len(d), len(d))].sum() for i in range(2000)]
        print(f"{name} minus plain, profit after dumping: ${d.sum():,.0f} (95% ${np.percentile(boot, 2.5):,.0f} to ${np.percentile(boot, 97.5):,.0f}) | market-days better / worse: {int((d > 0).sum())} / {int((d < 0).sum())}")


if __name__ == "__main__":
    {"prices": prices, "table": table, "auc": auc, "sim": sim, "sim_report": sim_report}[sys.argv[1]](*sys.argv[2:3])
