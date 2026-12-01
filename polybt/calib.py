"""Are sports prices right before the game? A calibration test over thousands of settled markets.

Every strategy so far paid to get in and paid again to get out. A position held to settlement pays once. So the
question becomes whether some band of prices is wrong on average: if tokens showing 90c win 93% of the time,
buying them and waiting is an edge that needs no speed.

For each settled sports market: the displayed price of its first token at 00:00 UTC on the day of the game (a
moment known in advance, hours before most games), and whether that token won (its last displayed price at
settlement, 0.97+ or 0.03-). Each market gives two observations, the token and its complement.

This is a screen, not a backtest: the displayed price is a midpoint or last trade, not a price that can be bought.
A band that looks mispriced here still has to be bought at real asks, with the fee, before it counts.
Markets come from the $10k+ lifetime-volume universe (hindsight, but it does not favour either side of a market).
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import config

URL = "https://clob.polymarket.com/prices-history"
CACHE = config.DATA / "calib_cache.jsonl"
BANDS = [0, .05, .10, .20, .35, .50, .65, .80, .90, .95, 1.0]


def candidates(universe: pd.DataFrame) -> pd.DataFrame:
    sp = universe[universe.fee_type.str.startswith("sports") & universe.closed_at.notna()].copy()
    sp["game_day"] = pd.to_datetime(sp.slug.fillna("").str.extract(r"(20\d{2}-[01]\d-[0-3]\d)")[0], utc=True, errors="coerce")
    sp = sp.dropna(subset=["game_day"])
    sp = sp[(sp.created_at < sp.game_day) & (sp.closed_at > sp.game_day)]   # listed before the day, settled after it began
    q = sp.question
    sp["kind"] = np.where(q.str.startswith("Spread"), "spread", np.where(q.str.contains("O/U"), "total",
                          np.where(q.str.contains(r" vs\.? | win on ", regex=True), "winner", "other")))
    sp["league"] = sp.slug.str.split("-").str[0]
    return sp


def _one(row) -> dict:
    start, end = int(row.game_day.timestamp()), int(row.closed_at.timestamp()) + 600
    r = requests.get(URL, params={"market": row.token_a, "startTs": start - 6 * 3600, "endTs": end, "fidelity": 10}, timeout=60)
    r.raise_for_status()
    h = [(x["t"], x["p"]) for x in r.json().get("history", []) if x["t"] <= end]   # the API appends today's price: drop it
    before = [p for t, p in h if t <= start]
    return {"market_id": row.market_id, "p0": before[-1] if before else None, "final": h[-1][1] if h else None}


def collect(universe: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Price at the start of the game day and the settlement of up to `n` randomly drawn settled sports markets."""
    cand = candidates(universe)
    cand = cand.sample(min(n, len(cand)), random_state=seed)
    done = {}
    if CACHE.exists():
        done = {r["market_id"]: r for r in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines())}
    todo = [r for r in cand.itertuples() if r.market_id not in done]
    config.DATA.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as out, ThreadPoolExecutor(6) as pool:
        def safe(row):
            try:
                return _one(row)
            except requests.RequestException:
                return None          # not cached: a later run asks again, and a failed call is not an observation
        for rec in pool.map(safe, todo):
            if rec:
                out.write(json.dumps(rec) + "\n")
                done[rec["market_id"]] = rec
    res = pd.DataFrame([done[m] for m in cand.market_id if m in done])
    return cand.merge(res, on="market_id")


def observations(d: pd.DataFrame) -> pd.DataFrame:
    """Two rows per settled market: (price, won) for the first token and for its complement."""
    d = d.dropna(subset=["p0", "final"])
    d = d[(d.final >= .97) | (d.final <= .03)]
    a = pd.DataFrame({"event_id": d.event_id, "market_id": d.market_id, "kind": d.kind, "league": d.league,
                      "fee_rate": d.fee_rate, "p": d.p0, "won": (d.final >= .97).astype(float)})
    b = a.assign(p=1 - a.p, won=1 - a.won)
    o = pd.concat([a, b], ignore_index=True)
    return o[(o.p > 0) & (o.p < 1)]


def table(o: pd.DataFrame, by: list[str] | None = None, n_boot: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Per price band: how often the token won against what it cost. `edge_c` = win rate - price, in cents per share;
    the interval resamples whole events (the markets of one game stand or fall together). `fee_c` is what buying costs."""
    o = o.assign(band=pd.cut(o.p, BANDS).astype(str))
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in o.groupby((by or []) + ["band"]):
        ev = g.groupby("event_id").agg(s=("won", "sum"), p=("p", "sum"), n=("won", "size"))
        pick = rng.integers(0, len(ev), (n_boot, len(ev)))
        boot = 100 * (ev.s.to_numpy()[pick].sum(1) - ev.p.to_numpy()[pick].sum(1)) / ev.n.to_numpy()[pick].sum(1)
        rows.append({**dict(zip((by or []) + ["band"], k if isinstance(k, tuple) else (k,))), "tokens": len(g), "events": len(ev),
                     "avg_price": g.p.mean(), "win_rate": g.won.mean(), "edge_c": 100 * (g.won.mean() - g.p.mean()),
                     "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                     "fee_c": 100 * (g.fee_rate * g.p * (1 - g.p)).mean()})
    return pd.DataFrame(rows)


def report(d: pd.DataFrame, name: str) -> str:
    o = observations(d)
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    out = [f"# Calibration of sports prices at the start of game day: {name}\n",
           f"{len(d):,} settled markets drawn at random; {d.p0.isna().sum():,} had no price at 00:00 UTC of game day, "
           f"{int(((d.final < .97) & (d.final > .03)).sum()):,} did not settle to 0 or 1 and are left out. "
           f"{len(o) // 2:,} markets remain, in {o.event_id.nunique():,} events, game days {d.game_day.min().date()} to {d.game_day.max().date()}.\n",
           "`edge_c` = win rate minus price, cents per share, before any cost. An interval that excludes zero means "
           "the band was mispriced. To trade it you pay about half the spread plus `fee_c` on top of the price shown.\n",
           "## All markets\n", fmt(table(o)), "## By kind of market\n", fmt(table(o, ["kind"])),
           "## Biggest leagues, favourites only (price 0.65 and above)\n"]
    fav = o[o.p >= .65]
    top = fav.league.value_counts().head(10).index
    g = fav[fav.league.isin(top)].groupby("league")
    out.append(fmt(pd.DataFrame({"tokens": g.size(), "events": g.event_id.nunique(), "avg_price": g.p.mean(),
                                 "win_rate": g.won.mean(), "edge_c": 100 * (g.won.mean() - g.p.mean())}).reset_index()))
    o.to_parquet(config.DATA / f"calib_{name}.parquet")
    path = config.ROOT / "reports" / f"calib_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
