"""Can the favourite-longshot bias be collected by resting a bid on the favourite before the game?

What the settlement test found (reports/confirm_sports_all.md): in spread and total markets, long shots bought at
the start of game day lost about a quarter of the stake, and favourites bought at the ask broke even after the
spread and the fee. The long-shot buyers' loss is therefore collected by whoever SELLS them the long shot, which on
Polymarket is the same as having a resting bid on the favourite filled. This tests that side:

  at 00:00 UTC on game day, pick favourite tokens (ask 65c or more, book no wider than 5c);
  rest ONE buy order of $100 at the best bid, re-priced once a second, until the game starts (or the day ends);
  whatever fills is held to settlement: $1 a share if the favourite wins. No fee (makers pay none), no exit.

Fills use the same pessimistic rules as maker.py: join the back of the queue, advance only on trades at our
price, filled in full when a trade prints through it. The danger is adverse selection: the bid is hit hardest when
someone knows the line is wrong. The report therefore compares favourites that filled with those that did not.
"""
import json

import numpy as np
import pandas as pd
import requests

from . import arb, config, maker

CACHE = config.DATA / "favbid_cache.jsonl"


def candidates(all_markets: pd.DataFrame) -> pd.DataFrame:
    """Favourite tokens chosen from the book at 00:00 UTC, as recorded by the settlement test (confirm_cache.jsonl):
    the first row of a market there is its first token, the second its second."""
    by_id = all_markets.set_index("market_id")
    rows = []
    for rec in config.read_jsonl(config.DATA / "confirm_cache.jsonl"):
        if rec.get("market_id") not in by_id.index or len(rec.get("rows", [])) != 2:
            continue
        m = by_id.loc[rec["market_id"]]
        for i, r in enumerate(rec["rows"]):
            if r.get("status") == "ok" and r["ask"] >= .65 and r.get("bid") == r.get("bid") and r["bid"] is not None \
                    and r["ask"] - r["bid"] <= config.MAX_SPREAD:
                rows.append({"market_id": rec["market_id"], "event_id": m.event_id, "question": m.question, "kind": m.kind,
                             "league": m.league, "game_day": m.game_day, "fee_rate": m.fee_rate,
                             "token": m.token_a if i == 0 else m.token_b, "other": m.token_b if i == 0 else m.token_a,
                             "ask0": r["ask"], "bid0": r["bid"], "won": r["won"], "taker_pnl": r["pnl"], "taker_cost": r["cost"]})
    # a market can be in the cache twice (a run stopped mid-write and repeated): one favourite, one order
    return pd.DataFrame(rows).drop_duplicates("token") if rows else pd.DataFrame(rows)


def _game_start(market_id: str):
    r = requests.get(f"https://gamma-api.polymarket.com/markets/{market_id}", timeout=30)
    t = r.json().get("gameStartTime") if r.ok else None
    return pd.Timestamp(t.replace(" ", "T").replace("+00", "+00:00")) if t else None


def _quote_one(c) -> dict:
    """The resting bid on one favourite, from 00:00 UTC of its game day until the game starts."""
    day = c.game_day
    t0 = int(day.value // 1000)
    start = _game_start(c.market_id)
    # quote only before the game: in play, the people hitting a resting bid are watching the match
    end_s = 86400 if start is None or start >= day + pd.Timedelta(days=1) else int((start - day).total_seconds())
    rec = {"token": c.token, "status": "ok", "quoted_s": max(end_s, 0), "start_known": start is not None}
    if end_s < 600:
        rec["status"] = "game started within ten minutes of midnight"
        return rec
    grid = np.arange(t0, t0 + end_s * 10**6, 10**6)
    top = arb.tops(c.token, grid)
    if top is None:
        rec["status"] = "no book file"
        return rec
    tape = maker.tape(c.token, c.other, f"{day:%Y-%m-%d}")
    tape = tape[tape.ts <= grid[-1]]
    res = maker.simulate(top, grid, tape, c.fee_rate, 0.15, sides=(+1,), cap_quotes=1)
    rec.update(shares=res["pos"], spent=-res["cash"], fills=res["fills"], rebate=res["rebate"],
               taker_sells_usd=float((tape[tape.side < 0].price * tape[tape.side < 0].shares).sum()))
    return rec


def run(cand: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Simulate the resting bid for `n` randomly drawn favourites. Each result is written as soon as it is known, so
    a run that is interrupted resumes; a download that fails is retried on the next run, never read as 'no fill'."""
    from concurrent.futures import ThreadPoolExecutor
    cand = cand.sample(min(n, len(cand)), random_state=seed)
    done = {r["token"]: r for r in config.read_jsonl(CACHE) if "token" in r}

    def safe(c):
        try:
            return _quote_one(c)
        except requests.RequestException:
            return None

    todo = [c for c in cand.itertuples() if c.token not in done]
    with config.open_jsonl(CACHE) as out, ThreadPoolExecutor(3) as pool:
        for rec in pool.map(safe, todo):
            if rec:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                done[rec["token"]] = rec
    return cand.merge(pd.DataFrame([done[t] for t in cand.token if t in done]), on="token")


def report(d: pd.DataFrame, name: str) -> str:
    ok = d[d.status == "ok"].copy()
    ok[["shares", "spent"]] = ok[["shares", "spent"]].fillna(0.0)
    ok["filled"] = ok.shares > 1e-9
    ok["pnl"] = ok.shares * ok.won - ok.spent
    f = ok[ok.filled]
    rng = np.random.default_rng(7)
    ev = f.groupby("event_id").agg(p=("pnl", "sum"), c=("spent", "sum"))
    pick = rng.integers(0, max(len(ev), 1), (4000, max(len(ev), 1)))
    boot = ev.p.to_numpy()[pick].sum(1) / ev.c.to_numpy()[pick].sum(1) if len(ev) else np.array([np.nan])
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    head = pd.DataFrame([{
        "favourites_quoted": len(ok), "filled": int(ok.filled.sum()), "share_filled": ok.filled.mean(),
        "usd_bought": f.spent.sum(), "avg_fill_price": f.spent.sum() / f.shares.sum() if len(f) else np.nan,
        "ask_at_midnight": f.ask0.mean(), "win_rate_filled": f.won.mean(), "win_rate_unfilled": ok[~ok.filled].won.mean(),
        "pnl": f.pnl.sum(), "return": f.pnl.sum() / f.spent.sum() if len(f) else np.nan,
        "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5), "events": len(ev), "rebate": f.rebate.sum()}])
    taker = pd.DataFrame([{"same_tokens_bought_at_the_ask": len(f), "return": f.taker_pnl.sum() / f.taker_cost.sum() if len(f) else np.nan,
                           "all_quoted_bought_at_the_ask": len(ok), "return_all": ok.taker_pnl.sum() / ok.taker_cost.sum()}])
    g = f.assign(band=pd.cut(f.ask0, [.65, .8, .9, .95, 1.0]).astype(str)).groupby("band")
    bands = pd.DataFrame({"filled": g.size(), "avg_fill_price": g.spent.sum() / g.shares.sum(), "win_rate": g.won.mean(),
                          "pnl": g.pnl.sum(), "return": g.pnl.sum() / g.spent.sum()}).reset_index()
    out = [f"# Resting a bid on the favourite before the game: {name}\n",
           f"{len(d):,} favourite tokens drawn; {int((d.status != 'ok').sum()):,} not quoted "
           f"({d[d.status != 'ok'].status.value_counts().to_dict()}). One $100 buy order at the best bid from 00:00 UTC to the "
           "game's start, back of the queue, held to settlement. `return` = profit over money spent; the interval resamples events.\n",
           "## Result\n", fmt(head),
           "## The same favourites bought outright at the ask at midnight (taker, fee paid)\n", fmt(taker),
           "## Filled orders by the favourite's ask at midnight\n", fmt(bands)]
    d.to_parquet(config.DATA / f"favbid_{name}.parquet")
    path = config.ROOT / "reports" / f"favbid_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
