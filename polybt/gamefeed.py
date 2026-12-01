"""Does a type of in-game event leave money on the table? An event study on Polymarket's own live score feed.

The archive recorded Polymarket's sports websocket (channel `sport_result`): for every live game, its score, period and
clock every few seconds. A change of score is an event; its type is what was scored and what it did to the game
(went ahead, equalised, extended a lead, cut a deficit). For each type this measures, on the scoring side's
win-the-game token:
  - how far the price moved in all, and how much of that had happened before the feed showed the new score;
  - whether the price kept going afterwards (the market under-reacts: buy the scorer) or came back (over-reacts:
    buy the other side), with both trades simulated on the recorded books, net of fees.
The event time is when the FEED showed the score, which anyone can subscribe to live, so "buy 1 s after the event"
is a pipeline that can be built. The play itself happened some seconds earlier, and traders with faster data or a
television act on that: how much of the move precedes the feed is exactly what the first measurement shows.
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import config, markets

FEED = os.environ.get("BOOK_ARCHIVE_FEED_URL", "")
DIR = config.DATA / "sportfeed"
GRIDIRON = {"nfl", "cfb"}
SKIP = {"nba", "cbb", "cwbb", "wnba", "cs2", "val", "dota2", "lol", "ufc"}  # a basket is not an event; esports scores are maps
TENNIS = {"atp", "wta", "challenger", "tennis-opticodds"}  # the feed's tennis score counts sets


def sport_of(league: str) -> str:
    return "gridiron" if league in GRIDIRON else "tennis" if league in TENNIS else "hockey" if league == "nhl" else "soccer"


def fetch_feed(day: str) -> pd.DataFrame:
    """Every score-feed message of one UTC day: t (recorder clock), game_id, league, score, period, elapsed."""
    path = DIR / f"feed_{day}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    key = os.environ["BOOK_ARCHIVE_KEY"]

    def minute(offset):
        r = requests.get(FEED, timeout=120, headers={"Authorization": f"Bearer {key}"}, params={
            "from": f"{day}T00:00", "offset": offset, "filters": json.dumps([{"channel": "sport_result"}])})
        r.raise_for_status()
        return r.text

    rows = []
    with ThreadPoolExecutor(8) as pool:
        for text in pool.map(minute, range(1440)):
            for line in text.splitlines():
                ts, _, body = line.partition(" ")
                try:
                    m = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(m, dict) and "gameId" in m:
                    rows.append({"t": ts, "game_id": str(m["gameId"]), "league": str(m.get("leagueAbbreviation", "")).lower(),
                                 "score": m.get("score"), "period": m.get("period"), "elapsed": m.get("elapsed")})
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df.t, utc=True)
    DIR.mkdir(parents=True, exist_ok=True)
    df.sort_values("t").to_parquet(path)
    return df


def score_events(feed: pd.DataFrame) -> pd.DataFrame:
    """One row per change of score: when the feed first showed it, which side scored (0 = the first number), how
    many points, and what it did to the game. Corrections (a score going down, both sides changing at once) and
    the point(s) after a touchdown are not events."""
    out = []
    for (game, league), g in feed[~feed.league.isin(SKIP)].sort_values("t").groupby(["game_id", "league"]):
        prev = None
        for r in g.itertuples():
            m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(r.score))
            if not m:
                continue
            cur = (int(m[1]), int(m[2]))
            if prev and cur != prev:
                d = (cur[0] - prev[0], cur[1] - prev[1])
                if min(d) == 0 and max(d) > 0:
                    side, pts = (0, d[0]) if d[0] else (1, d[1])
                    mine, theirs = prev[side], prev[1 - side]
                    after = mine + pts - theirs
                    if league in GRIDIRON:
                        kind = "touchdown" if pts >= 6 else "field_goal" if pts == 3 else None  # 1-2: conversions, safeties
                    else:
                        kind = ("set" if league in TENNIS else "goal") if pts == 1 else None
                    if kind:
                        effect = ("go_ahead" if after > 0 and mine <= theirs else "equaliser" if after == 0
                                  else "extends_lead" if mine > theirs else "cuts_deficit")
                        out.append({"game_id": game, "league": league, "t": r.t, "side": side, "points": pts,
                                    "kind": kind, "effect": effect, "period": r.period, "margin_after": after})
            prev = cur
    return pd.DataFrame(out)


def game_tokens(day: str, universe: pd.DataFrame) -> pd.DataFrame:
    """For each game of the day: the two win-the-game tokens, in the order of the score's two numbers.
    game_id comes from the Gamma event; the score, the event title and the outcomes all list the same side first
    (checked per run against which token ended near 1: see `order_check` in the report)."""
    path = DIR / f"games_{day}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # a game's slug carries its local date; an evening game in the US is played on the next UTC day
    days = [day, str((pd.Timestamp(day) - pd.Timedelta(days=1)).date())]
    sports = universe[universe.fee_type.str.startswith("sports") & universe.slug.fillna("").str.contains("|".join(days))]
    by_id = universe.set_index("market_id")
    rows = []
    for event_id in sports.event_id.dropna().unique():
        r = requests.get(f"https://gamma-api.polymarket.com/events/{event_id}", timeout=60)
        if not r.ok or not r.json().get("gameId"):
            continue
        ev = r.json()
        ml = [m for m in ev.get("markets", []) if m.get("sportsMarketType") == "moneyline" and m["id"] in by_id.index]
        teams = [t.strip() for t in re.split(r"\s+vs\.?\s+", ev.get("title", ""))]
        pick = None
        two_way = [m for m in ml if json.loads(m["outcomes"])[0] != "Yes"]
        if two_way:
            u = by_id.loc[two_way[0]["id"]]
            pick = (u.name, u.token_a, u.name, u.token_b)
        elif len(teams) == 2:  # soccer: one Yes/No market per side ("Will X win?"); the draw market is left out
            side = {}
            for m in ml:
                label = (m.get("groupItemTitle") or m["question"]).lower()
                for i, team in enumerate(teams):
                    if team.lower() in label and "draw" not in label:
                        side[i] = by_id.loc[m["id"]]
            if len(side) == 2:
                pick = (side[0].name, side[0].token_a, side[1].name, side[1].token_a)
        if pick:
            u = by_id.loc[pick[0]]
            rows.append({"game_id": str(ev["gameId"]), "event_id": str(event_id), "title": ev.get("title"),
                         "market_0": pick[0], "token_0": pick[1], "market_1": pick[2], "token_1": pick[3],
                         "fee_type": u.fee_type, "fee_rate": u.fee_rate, "min_size": u.min_size, "final_score": ev.get("score")})
    df = pd.DataFrame(rows)
    DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def event_signals(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Two mirror trades per event: buy the side that scored (`follow`) and buy the other side (`fade`). They pay
    the same costs, so half their sum is the cost of trading and half their difference is what the direction earns."""
    e = events.merge(games, on="game_id")
    out = []
    for r in e.itertuples():
        sport = sport_of(r.league)
        for how, s in (("follow", r.side), ("fade", 1 - r.side)):
            out.append({"signal_id": f"{r.game_id}:{r.t.value}:{how}", "source": f"{sport}|{r.kind}|{r.effect}|{how}",
                        "t0": r.t, "token": getattr(r, f"token_{s}"), "market_id": getattr(r, f"market_{s}"),
                        "event_id": r.event_id, "question": r.title, "fee_type": r.fee_type, "fee_rate": r.fee_rate,
                        "min_size": r.min_size, "impact_frac": np.nan, "league": r.league, "kind": r.kind,
                        "effect": r.effect, "how": how, "side": "yes"})
    return pd.DataFrame(out)


def price_paths(lat: pd.DataFrame) -> pd.DataFrame:
    """Per event type, on the scorer's token: the whole move, the part done before the feed showed the score, and
    what was still to come 10 s after it. From latency.measure rows (kind 'post' = real events)."""
    d = lat[lat.kind == "post"].dropna(subset=["p-300", "p0", "p10", "p300"]).copy()
    d["total"], d["before_feed"], d["after_10s"] = d.p300 - d["p-300"], d.p0 - d["p-300"], d.p300 - d.p10
    g = d.groupby("handle")
    return pd.DataFrame({"events": g.size(), "total_move": g.total.mean(), "before_feed": g.before_feed.mean(),
                         "first_10s": (d.p10 - d.p0).groupby(d.handle).mean(), "after_10s": g.after_10s.mean(),
                         "after_10s_median": g.after_10s.median(),
                         "after_10s_t": g.after_10s.mean() / (g.after_10s.std() / np.sqrt(g.size()))}).reset_index()
