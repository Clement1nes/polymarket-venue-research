"""Is the same game priced differently on Polymarket and on Kalshi, by more than both venues' fees?

A team to win on one venue plus the other team to win on the other pays $1 whoever wins (no ties in the NBA, NHL
or NFL game-winner markets used; a tie or a cancelled game is settled by each venue's own rule, which is a risk
this cannot price). If the two asks and both taker fees sum to under $1, that is an arbitrage held to the final
whistle.

Data, and what it can and cannot show:
  Polymarket  recorded order book (the archive), best bid/offer and their sizes at each minute end.
  Kalshi      public per-minute candlesticks: the closing best bid and offer of each minute. NO SIZE, NO DEPTH.
So this measures whether the quoted prices ever disagreed by more than the costs, minute by minute. It cannot
say how much could be bought on Kalshi at that price, and a one-minute grid cannot tell a gap that stood for the
whole minute from one that lasted an instant: only gaps present at consecutive minute ends are counted as
lasting. Minutes for which Kalshi published no candle are skipped, never filled in from the last quote.

Kalshi's taker fee is taken as 0.07 * p * (1 - p) a contract (its general schedule; rounding up to a cent an
order is ignored, which flatters the result slightly).
"""
import difflib
import json
import time

import numpy as np
import pandas as pd
import requests

from . import arb, config

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = {"nba": "KXNBAGAME", "nhl": "KXNHLGAME", "nfl": "KXNFLGAME"}
KALSHI_FEE = 0.07
BEFORE_S, AFTER_S = 12 * 3600, 4 * 3600      # window around the scheduled start


def _get(url, **params):
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def polymarket_games(start: str, end: str) -> pd.DataFrame:
    """Settled game-winner markets of the three leagues whose end date falls in [start, end)."""
    rows, offset = [], 0
    while offset < 2000:
        page = _get("https://gamma-api.polymarket.com/markets", closed="true", limit=100, offset=offset,
                    sports_market_types="moneyline", end_date_min=f"{start}T00:00:00Z", end_date_max=f"{end}T00:00:00Z")
        for m in page:
            s = (m.get("slug") or "").split("-")
            tokens, prices = json.loads(m.get("clobTokenIds") or "[]"), json.loads(m.get("outcomePrices") or "[]")
            if len(s) == 6 and s[0] in SERIES and len(tokens) == 2 and len(prices) == 2 and m.get("gameStartTime"):
                rows.append({"league": s[0], "date": "-".join(s[3:]), "abbr": s[1:3], "market_id": m["id"], "slug": m["slug"],
                             "outcomes": json.loads(m["outcomes"]), "token_0": tokens[0], "final_0": float(prices[0]),
                             "fee_rate": float((m.get("feeSchedule") or {}).get("rate", 0)) if m.get("feesEnabled") else 0.0,
                             "start": pd.Timestamp(m["gameStartTime"].replace(" ", "T").replace("+00", "+00:00"))})
        if len(page) < 100:
            break
        offset += 100
    return pd.DataFrame(rows)


def kalshi_games(league: str, dates: set) -> pd.DataFrame:
    """Settled game-winner events of one league on the given dates: one row a game, with both teams' markets."""
    rows, cursor = [], None
    want = {pd.Timestamp(d).strftime("%y%b%d").upper(): d for d in dates}       # 26NOV14 -> 2026-11-14
    for _ in range(40):
        page = _get(f"{KALSHI}/markets", series_ticker=SERIES[league], status="settled", limit=1000, **({"cursor": cursor} if cursor else {}))
        for m in page["markets"]:
            tag = m["event_ticker"].split("-")[1][:7]
            if tag in want:
                rows.append({"event": m["event_ticker"], "date": want[tag], "ticker": m["ticker"], "team": m["ticker"].rsplit("-", 1)[1].lower(),
                             "won": m.get("result") == "yes"})
        cursor = page.get("cursor")
        tags = [m["event_ticker"].split("-")[1][:7] for m in page["markets"]]
        if not cursor or not page["markets"] or (tags and pd.to_datetime(tags[-1], format="%y%b%d") < pd.Timestamp(min(dates)) - pd.Timedelta(days=3)):
            break                                                                # newest first: past the dates wanted
    d = pd.DataFrame(rows)
    return d[d.groupby("event").ticker.transform("size") == 2] if len(d) else d


def _sim(a: str, b: str) -> float:
    return 1.0 if a == b else (0.9 if a.startswith(b) or b.startswith(a) else (difflib.SequenceMatcher(None, a, b).ratio() if a[0] == b[0] else 0.0))


def match(pm: pd.DataFrame, ks: pd.DataFrame) -> pd.DataFrame:
    """Pair each Polymarket game with the Kalshi event of the same league and date whose team codes fit best. The
    venues abbreviate some teams differently, so a pairing is kept only if both venues agree on who won."""
    rows = []
    for g in pm.itertuples():
        best = None
        for ev, k in ks[(ks.league == g.league) & (ks.date == g.date)].groupby("event"):
            for k0, k1 in ((k.iloc[0], k.iloc[1]), (k.iloc[1], k.iloc[0])):
                s0, s1 = _sim(g.abbr[0], k0.team), _sim(g.abbr[1], k1.team)
                if min(s0, s1) >= 0.5 and (best is None or s0 + s1 > best[0]):
                    best = (s0 + s1, ev, k0, k1)
        if best and bool(best[2].won) == (g.final_0 >= .97) and bool(best[3].won) == (g.final_0 <= .03):
            rows.append({**g._asdict(), "event": best[1], "k_ticker_0": best[2].ticker, "k_ticker_1": best[3].ticker})
    return pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")


def kalshi_quotes(league: str, ticker: str, t0: int, t1: int) -> pd.DataFrame:
    """Closing best bid and offer of each minute Kalshi published a candle for: index = minute end (s)."""
    cs = _get(f"{KALSHI}/series/{SERIES[league]}/markets/{ticker}/candlesticks", start_ts=t0, end_ts=t1, period_interval=1)["candlesticks"]
    f = lambda c, k: float(c[k]["close_dollars"]) if c.get(k) and c[k].get("close_dollars") is not None else np.nan
    return pd.DataFrame({"bid": [f(c, "yes_bid") for c in cs], "ask": [f(c, "yes_ask") for c in cs]},
                        index=pd.Index([c["end_period_ts"] for c in cs], name="t")).dropna()


def edges(pm_top: np.ndarray, k0: pd.DataFrame, k1: pd.DataFrame, fee_rate: float) -> pd.DataFrame:
    """pm_top: 4 x minutes (ask, ask size, bid, bid size of Polymarket's first team) on the minutes both Kalshi
    markets have a candle (k0, k1 aligned to them). Edge a share of each of the two bundles, after both fees."""
    ask, asz, bid, bsz = pm_top
    cost = lambda p, rate: p + rate * p * (1 - p)
    hedge1 = np.minimum(k1.ask.to_numpy(), 1 - k0.bid.to_numpy())      # Kalshi: team 1 to win, as Yes on it or No on team 0
    hedge0 = np.minimum(k0.ask.to_numpy(), 1 - k1.bid.to_numpy())
    return pd.DataFrame({"t": k0.index, "edge_pm0": 1 - cost(ask, fee_rate) - cost(hedge1, KALSHI_FEE), "pm0_shares": asz,
                         "edge_pm1": 1 - cost(1 - bid, fee_rate) - cost(hedge0, KALSHI_FEE), "pm1_shares": bsz,
                         "pm_mid": (ask + bid) / 2, "k_mid": (k0.ask.to_numpy() + k0.bid.to_numpy()) / 2})


def run(start: str, end: str) -> pd.DataFrame:
    """Every matched game: one row a minute. Resumable (data/xvenue.jsonl holds each finished game)."""
    pm = polymarket_games(start, end)
    ks = pd.concat([kalshi_games(lg, set(pm[pm.league == lg].date)).assign(league=lg) for lg in pm.league.unique()])
    games = match(pm, ks)
    print(f"Polymarket games {len(pm)}, Kalshi events {ks.event.nunique()}, matched with the same winner {len(games)}")
    path = config.DATA / "xvenue.jsonl"
    done = {r["market_id"] for r in config.read_jsonl(path)}
    with config.open_jsonl(path) as out:
        for g in games.itertuples():
            if g.market_id in done:
                continue
            s = int(g.start.timestamp())
            k0, k1 = (kalshi_quotes(g.league, t, s - BEFORE_S, s + AFTER_S) for t in (g.k_ticker_0, g.k_ticker_1))
            both = k0.index.intersection(k1.index)
            rec = {"market_id": g.market_id, "slug": g.slug, "league": g.league, "start": s, "minutes": []}
            if len(both):
                top = arb.tops(g.token_0, both.to_numpy(np.int64) * 10**6)
                if top is not None:
                    e = edges(top, k0.loc[both], k1.loc[both], g.fee_rate).dropna()
                    rec["minutes"] = e.round(5).to_dict("records")
            out.write(json.dumps(rec) + "\n")
            out.flush()
    rows = [{"slug": r["slug"], "league": r["league"], "start": r["start"], **m}
            for r in config.read_jsonl(path) if r["market_id"] in set(games.market_id) for m in r["minutes"]]
    return pd.DataFrame(rows)


def report(d: pd.DataFrame, name: str) -> str:
    d = d.assign(phase=np.where(d.t < d.start, "before the game", "in play"), edge=d[["edge_pm0", "edge_pm1"]].max(axis=1)).sort_values(["slug", "t"])
    d["shares"] = np.where(d.edge_pm0 >= d.edge_pm1, d.pm0_shares, d.pm1_shares)
    on = d.edge > 0
    # a gap counts as lasting when the minute before (in Kalshi's published minutes, at most 2 minutes earlier) had one too
    prev_on = on.groupby(d.slug).shift(1, fill_value=False) & (d.t - d.groupby("slug").t.shift(1) <= 120)
    d["lasting"] = on & prev_on
    d["paper_usd"] = np.where(on, d.edge * np.minimum(d.shares, 500), 0.0)     # Polymarket's top size, at most 500 shares; Kalshi's size unknown
    g = d.groupby("phase")
    summ = pd.DataFrame({"games": g.slug.nunique(), "minutes_compared": g.size(), "minutes_with_a_gap": g.edge.apply(lambda e: int((e > 0).sum())),
                         "of_which_lasting": g.lasting.sum(), "games_with_a_lasting_gap": g.apply(include_groups=False, func=lambda x: x[x.lasting].slug.nunique()),
                         "median_edge_when_lasting": g.apply(include_groups=False, func=lambda x: x[x.lasting].edge.median()),
                         "paper_usd_lasting": g.apply(include_groups=False, func=lambda x: x[x.lasting].paper_usd.sum()),
                         "median_abs_mid_difference": g.apply(include_groups=False, func=lambda x: (x.pm_mid - x.k_mid).abs().median()),
                         "median_edge_all_minutes": g.edge.median()}).reset_index()
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.4f}") + "\n```\n"
    top = d[d.lasting].assign(time=lambda x: pd.to_datetime(x.t, unit="s").dt.strftime("%m-%d %H:%M")).sort_values("edge", ascending=False)
    out = [f"# Polymarket against Kalshi, the same games: {name}\n",
           "One row a minute for which Kalshi published a candle for both teams. `edge` = $1 less the cheaper of the two "
           "cross-venue bundles, after both venues' taker fees. Kalshi's size at its quote is NOT known.\n",
           fmt(summ), "## Largest lasting gaps\n",
           fmt(top.head(20)[["slug", "time", "phase", "edge", "shares", "pm_mid", "k_mid"]]) if len(top) else "None.\n"]
    d.to_parquet(config.DATA / f"xvenue_{name}.parquet")
    path = config.ROOT / "reports" / f"xvenue_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
