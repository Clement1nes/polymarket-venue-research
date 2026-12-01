"""Pipeline stages. Each writes a file under data/ or reports/ that the next stage reads, so any stage can be rerun.

  python -m polybt.run universe 2026-11-01 2026-11-12   market metadata from Gamma
  python -m polybt.run keyword                          keyword-baseline signals from the archive
  python -m polybt.run jev-score --budget-usd 3         live Jev calls (needs TYPESAFE_API_KEY and the owner's OK)
  python -m polybt.run jev-signals                      signals from cached Jev answers
  python -m polybt.run jev-score --sports --budget-usd 0.1 ; jev-signals --sports ; simulate sports     the sports run
  python -m polybt.run simulate keyword                 fills, exits, random baseline, report (needs L2 data)
  python -m polybt.run hurdle 2026-11-01                cost of a random round trip on a day with free L2 data
  python -m polybt.run pricecheck keyword               free look at 1-minute displayed prices around signals (no P&L)
  python -m polybt.run xpull --handles A,B --start 2026-11-06 --end 2026-11-16 --budget-usd 3   posts of chosen accounts (paid)
  python -m polybt.run latency NAME --posts x           post vs market timing from L2 books (measurement, no P&L)
  python -m polybt.run arb NAME 2026-11-15 --kind sports     guaranteed-payout bundles in one-winner events, second by second
  python -m polybt.run ladder START END --leagues nba,cfb    the same across the lines of one game (Over 2.5 + Under 3.5)
  python -m polybt.run rewards 2026-11-06 2026-11-07         liquidity rewards for quotes resting deep in the reward band
  python -m polybt.run xvenue NAME 2026-11-14 2026-11-17     the same games on Polymarket and Kalshi, minute by minute
  python -m polybt.run crypto NAME 2026-11-10                15-minute Bitcoin markets against Binance one-second prices
  python -m polybt.run markout NAME 2026-11-01 --kind politics   what resting orders keep of the spread, from every recorded trade
  python -m polybt.run maker NAME 2026-11-01 --kind politics     backtest of a small passive maker with a position cap
  python -m polybt.run flow NAME 2026-11-15 --kind sports        follow large trades: buy after big sweeps, small ones as control
  python -m polybt.run calib NAME --n 8000                       are sports prices right before the game? (free, settled markets)
  python -m polybt.run confirm NAME --n 600                      buy the screen's markets at real asks, hold to settlement
  python -m polybt.run favbid NAME --all-markets 2026-11-07 2026-11-09   rest a bid on pre-game favourites, hold to settlement
  python -m polybt.run events NAME 2026-11-15 [more days]   in-game score events from Polymarket's feed: price paths and both trades
"""
import argparse

import numpy as np
import pandas as pd

from . import archive, config, jev, markets, report, signals, sim


def _matcher(sports: bool = False):
    m = markets.load_universe()
    if sports:  # every sports market: Yes/No props, team-named winners and spreads, Over/Under totals
        return markets.Matcher(m[m.fee_type.str.startswith("sports")])
    return markets.Matcher(m[m.outcome_a == "Yes"])  # the general run: Yes/No markets of every category


def _match_delays(sig: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Seconds Polymarket holds a marketable order on each signal's market (CLOB `seconds_delay`: 0 on futures,
    1 on the game markets checked 2026-11-16). Read today, so a delay changed since the trade date would be wrong;
    a market the endpoint no longer returns falls back to the 3 s worst case in config."""
    import requests
    cond = universe.set_index("market_id").condition_id
    delays = {}
    for mid in sig.market_id.unique():
        r = requests.get(f"https://clob.polymarket.com/markets/{cond[mid]}", timeout=30)
        delays[mid] = float(r.json().get("seconds_delay")) if r.ok and r.json().get("seconds_delay") is not None else np.nan
    return sig.market_id.map(delays)


def _posts(source: str = "archive"):
    if source == "x":
        from . import xpull
        return xpull.load()
    return archive.load_posts()


def _save(df, name):
    path = config.DATA / f"{name}.parquet"
    df.to_parquet(path)
    print(f"{len(df)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("universe"); u.add_argument("start"); u.add_argument("end")
    sub.add_parser("keyword")
    j = sub.add_parser("jev-score"); j.add_argument("--budget-usd", type=float, required=True); j.add_argument("--max-posts", type=int)
    j.add_argument("--sports", action="store_true"); j.add_argument("--posts", default="archive", choices=["archive", "x"])
    js = sub.add_parser("jev-signals"); js.add_argument("--sports", action="store_true")
    js.add_argument("--posts", default="archive", choices=["archive", "x"])
    xp = sub.add_parser("xpull"); xp.add_argument("--handles", required=True); xp.add_argument("--start", required=True)
    xp.add_argument("--end", required=True); xp.add_argument("--budget-usd", type=float, required=True)
    lt = sub.add_parser("latency"); lt.add_argument("name"); lt.add_argument("--posts", default="x", choices=["archive", "x"])
    lt.add_argument("--relevance", default="jev", choices=["jev", "words"])
    s = sub.add_parser("simulate"); s.add_argument("name"); s.add_argument("--random-per-signal", type=int, default=20)
    h = sub.add_parser("hurdle"); h.add_argument("day"); h.add_argument("--markets", type=int, default=30)
    h.add_argument("--per-market", type=int, default=20); h.add_argument("--fee-type", default="politics_fees")
    p = sub.add_parser("pricecheck"); p.add_argument("name")
    ab = sub.add_parser("arb"); ab.add_argument("name"); ab.add_argument("days", nargs="+")
    ab.add_argument("--kind", default="sports", choices=["sports", "nofee", "other"]); ab.add_argument("--limit", type=int, default=100)
    ab.add_argument("--max-legs", type=int, default=8)
    mo = sub.add_parser("markout"); mo.add_argument("name"); mo.add_argument("days", nargs="+")
    mo.add_argument("--kind", default="politics", choices=["politics", "nofee", "sports"]); mo.add_argument("--limit", type=int, default=250)
    mk = sub.add_parser("maker"); mk.add_argument("name"); mk.add_argument("days", nargs="+")
    mk.add_argument("--kind", default="politics", choices=["politics", "nofee"]); mk.add_argument("--limit", type=int, default=250)
    fl = sub.add_parser("flow"); fl.add_argument("name"); fl.add_argument("days", nargs="+")
    fl.add_argument("--kind", default="politics", choices=["politics", "nofee", "sports"]); fl.add_argument("--limit", type=int, default=250)
    cb = sub.add_parser("calib"); cb.add_argument("name"); cb.add_argument("--n", type=int, default=8000)
    cc = sub.add_parser("confirm"); cc.add_argument("name"); cc.add_argument("--n", type=int, default=600)
    cc.add_argument("--n-screen", type=int, default=9000); cc.add_argument("--kinds", default="total,spread,winner")
    cc.add_argument("--all-markets", nargs=2, metavar=("START", "END"), help="use every settled sports market ending in this range, no volume floor")
    fb = sub.add_parser("favbid"); fb.add_argument("name"); fb.add_argument("--n", type=int, default=400)
    fb.add_argument("--all-markets", nargs=2, required=True, metavar=("START", "END"))
    fw = sub.add_parser("favweekend"); fw.add_argument("start"); fw.add_argument("end"); fw.add_argument("--markets", type=int, default=2000)
    rwp = sub.add_parser("rewards"); rwp.add_argument("days", nargs="+")
    xv = sub.add_parser("xvenue"); xv.add_argument("name"); xv.add_argument("start"); xv.add_argument("end")
    cr = sub.add_parser("crypto"); cr.add_argument("name"); cr.add_argument("days", nargs="+")
    ld = sub.add_parser("ladder"); ld.add_argument("start"); ld.add_argument("end"); ld.add_argument("--leagues", required=True)
    ld.add_argument("--groups", type=int, default=20)
    e = sub.add_parser("events"); e.add_argument("name"); e.add_argument("days", nargs="+"); e.add_argument("--latency", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "xpull":
        from . import xpull
        before = xpull.balance_usd()
        res = xpull.pull(a.handles.split(","), pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC"), a.budget_usd)
        return print(res, "| balance USD", round(before, 2), "->", round(xpull.balance_usd(), 2))
    if a.cmd == "latency":
        from . import latency
        pairs = latency.pairs_from(_posts(a.posts), _matcher(sports=True), jev.load_cache() if a.relevance == "jev" else None)
        print(len(pairs), "pairs,", pairs.post_id.nunique() if len(pairs) else 0, "posts")
        return print(latency.report(latency.measure(pairs), a.name, note=f"Posts: {a.posts}. Relevance: {a.relevance}."))
    if a.cmd == "events":
        from . import gamefeed, latency, stats
        universe = markets.load_universe()
        games = pd.concat([gamefeed.game_tokens(d, universe) for d in a.days], ignore_index=True).drop_duplicates("game_id")
        ev = pd.concat([gamefeed.score_events(gamefeed.fetch_feed(d)) for d in a.days], ignore_index=True).merge(games, on="game_id")
        print(len(ev), "score events in games with a win-the-game market;", ev.groupby(["league", "kind"]).size().to_dict())
        sport = ev.league.map(gamefeed.sport_of)
        pairs = pd.DataFrame({"post_id": range(len(ev)), "handle": sport + "|" + ev.kind + "|" + ev.effect, "t0": ev.t,
                              "market_id": ev.game_id, "question": ev.title, "league": ev.league,
                              "token": [r[f"token_{r.side}"] for _, r in ev.iterrows()]})
        lat = latency.measure(pairs)
        lat.to_parquet(config.DATA / f"eventpaths_{a.name}.parquet")
        paths = gamefeed.price_paths(lat)
        real = lat[lat.kind == "post"].dropna(subset=["p-300", "p300"])
        check = (real.p300 > real["p-300"]).groupby(real.league).agg(["size", "mean"]).reset_index()
        sig = gamefeed.event_signals(ev.drop(columns=[c for c in ev.columns if c.startswith(("token_", "market_", "fee_", "min_")) or c in ("event_id", "title", "final_score")]),
                                     games)
        sig["match_delay_s"] = _match_delays(sig, universe)
        _save(sig, f"signals_events_{a.name}")
        trades = sim.simulate(sig)
        _save(trades, f"trades_events_{a.name}")
        s = stats.summarize(trades)
        s[["type", "how"]] = s.source.str.rsplit("|", n=1, expand=True)
        prim = s[(s.latency_s == a.latency) & (s.horizon_s == config.PRIMARY["horizon_s"]) & (s.size_usd == config.PRIMARY["size_usd"])]
        wide = prim.pivot(index="type", columns="how", values=["trades", "mean_pnl", "ci_lo", "ci_hi", "win_rate"])
        wide.columns = [f"{b}_{c}" for b, c in wide.columns]
        wide["cost_per_trade"] = -(wide.mean_pnl_follow + wide.mean_pnl_fade) / 2
        wide["direction_edge"] = (wide.mean_pnl_follow - wide.mean_pnl_fade) / 2
        fmt = lambda d: "```\n" + d.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
        by_lat = s[(s.horizon_s == config.PRIMARY["horizon_s"]) & (s.size_usd == config.PRIMARY["size_usd"])].pivot_table(
            index=["type", "how"], columns="latency_s", values="mean_pnl").reset_index()
        by_hold = s[(s.latency_s == a.latency) & (s.size_usd == config.PRIMARY["size_usd"])].pivot_table(
            index=["type", "how"], columns="horizon_s", values="mean_pnl").reset_index()
        out = [f"# In-game events: {a.name}\n", f"Days: {', '.join(a.days)}. Event time = when Polymarket's own score feed showed the new score.\n",
               "## Price of the scoring side's win token around the event (mid or one-sided level; not a fill price)\n",
               "`total_move`: -5 min to +5 min. `before_feed`: done before the feed showed the score. `first_10s`: the next 10 s. "
               "`after_10s`: +10 s to +5 min, the only part a trade triggered by the feed could still catch (t above 2 or below -2 = unlikely to be chance).\n",
               fmt(paths),
               f"## The two mirror trades, {a.latency} s after the feed, {config.PRIMARY['horizon_s']} s hold, ${config.PRIMARY['size_usd']}, net of fees\n",
               "`follow` buys the side that scored, `fade` buys the other side. `cost_per_trade` = what both lose on average; "
               "`direction_edge` = what following earns over fading, per trade, before that cost.\n", fmt(wide.reset_index()),
               "## Mean net P&L per trade by latency\n", fmt(by_lat), "## Mean net P&L per trade by hold\n", fmt(by_hold),
               "## Check: share of events after which the scorer's token was higher 5 min later than 5 min before (near 1 = score order read correctly)\n", fmt(check),
               "## Order outcomes\n", fmt(trades.groupby("status").size().rename("rows").reset_index())]
        path = config.ROOT / "reports" / f"events_{a.name}.md"
        path.write_text("\n".join(out), encoding="utf-8")
        return print(path)
    if a.cmd == "arb":
        import requests
        from . import arb
        u = markets.load_universe()
        nr = u[u.neg_risk]
        eps, cover = [], []
        for day in a.days:
            d0 = pd.Timestamp(day, tz="UTC")
            live = nr[(nr.created_at < d0 + pd.Timedelta(days=1)) & (nr.closed_at.isna() | (nr.closed_at > d0))]
            sports = live.fee_type.str.startswith("sports")
            if a.kind == "sports":  # a game's markets exist for weeks; only the day it is played has anything to scan
                prev = str((d0 - pd.Timedelta(days=1)).date())
                pick = live[sports & live.slug.fillna("").str.contains(f"{day}|{prev}")]
            else:
                pick = live[~sports & ((live.fee_rate == 0) if a.kind == "nofee" else True)]
            # most-traded first, so a capped run covers the events where size could be done (hindsight is harmless
            # here: this counts arbitrages that existed, it does not pick trades)
            ids = pick.groupby("event_id").volume_hindsight.sum().sort_values(ascending=False).index[: a.limit]
            legs = arb.event_legs(ids, a.max_legs)
            delays = {}
            if a.kind == "sports":
                for c in legs.condition_id.unique():
                    resp = requests.get(f"https://clob.polymarket.com/markets/{c}", timeout=30)
                    delays[c] = float(resp.json().get("seconds_delay") or 0) if resp.ok else 3.0
            print(day, len(ids), "events picked,", legs.event_id.nunique(), "are complete sets of 2 to", a.max_legs, "outcomes")
            e, c = arb.scan(legs, day, delays)
            eps.append(e); cover.append(c)
        return print(arb.report(pd.concat(eps, ignore_index=True), pd.concat(cover, ignore_index=True), a.name,
                                note=f"Days: {', '.join(a.days)}. Events: {a.kind}, up to {a.limit} a day, up to {a.max_legs} outcomes."))
    if a.cmd == "markout":
        from . import markout
        u = markets.load_universe()
        d0 = pd.Timestamp(a.days[0], tz="UTC")
        live = u[(u.created_at < d0) & (u.closed_at.isna() | (u.closed_at > d0 + pd.Timedelta(days=len(a.days))))]
        if a.kind == "sports":  # the win-the-game markets of the games played on those days: in-play flow
            games = pd.concat([pd.read_parquet(config.DATA / "sportfeed" / f"games_{d}.parquet") for d in a.days])
            pick = u[u.market_id.isin(set(games.market_0) | set(games.market_1))]
        else:
            pick = live[(live.fee_type == "politics_fees") if a.kind == "politics" else (live.fee_rate == 0)]
            pick = pick[~pick.fee_type.str.startswith("sports")]
        pick = pick.sort_values("volume_hindsight", ascending=False).head(a.limit)
        rebate = pick.fee_type.map(lambda f: 0.15 if f.startswith("sports") else 0.20 if f.startswith("crypto") else 0.25)
        tok = pd.concat([pd.DataFrame({"token": pick[c], "fee_type": pick.fee_type, "fee_rate": pick.fee_rate,
                                       "rebate_rate": rebate, "question": pick.question}) for c in ("token_a", "token_b")])
        return print(markout.run(tok.drop_duplicates("token"), a.days, a.name,
                                 note=f"Days: {', '.join(a.days)}. The {a.limit} most-traded `{a.kind}` markets, both tokens."))
    if a.cmd == "maker":
        from . import maker
        u = markets.load_universe()
        d0 = pd.Timestamp(a.days[0], tz="UTC")
        live = u[(u.created_at < d0) & (u.closed_at.isna() | (u.closed_at > d0 + pd.Timedelta(days=len(a.days))))]
        pick = live[(live.outcome_a == "Yes") & ((live.fee_type == "politics_fees") if a.kind == "politics" else (live.fee_rate == 0))]
        pick = pick[~pick.fee_type.str.startswith("sports")].sort_values("volume_hindsight", ascending=False).head(a.limit)
        pick = pick.assign(rebate_rate=0.25)
        return print(maker.run(pick, a.days, a.name, note=f"Days: {', '.join(a.days)}. The {a.limit} most-traded `{a.kind}` markets."))
    if a.cmd == "flow":
        from . import flow
        u = markets.load_universe()
        d0 = pd.Timestamp(a.days[0], tz="UTC")
        if a.kind == "sports":
            games = pd.concat([pd.read_parquet(config.DATA / "sportfeed" / f"games_{d}.parquet") for d in a.days])
            pick = u[u.market_id.isin(set(games.market_0) | set(games.market_1))]
        else:
            live = u[(u.created_at < d0) & (u.closed_at.isna() | (u.closed_at > d0 + pd.Timedelta(days=len(a.days))))]
            pick = live[(live.fee_type == "politics_fees") if a.kind == "politics" else (live.fee_rate == 0)]
            pick = pick[~pick.fee_type.str.startswith("sports")]
        pick = pick.sort_values("volume_hindsight", ascending=False).head(a.limit).copy()
        sig = flow.signals(pick, a.days)
        if a.kind == "sports" and len(sig):
            sig["match_delay_s"] = _match_delays(sig, u)
        _save(sig, f"signals_flow_{a.name}")
        trades = sim.simulate(sig)
        _save(trades, f"trades_flow_{a.name}")
        return print(report.write(trades, f"flow_{a.name}", note=f"Days: {', '.join(a.days)}. Buying after sweeps of each size in the "
                                  f"{a.limit} most-traded `{a.kind}` markets; `c` is the small-trade control."))
    if a.cmd == "calib":
        from . import calib
        return print(calib.report(calib.collect(markets.load_universe(), a.n), a.name))
    if a.cmd == "confirm":
        from . import calib, confirm
        if a.all_markets:   # every settled sports market of those days, whatever it went on to trade
            d = confirm.all_settled_sports_markets(*a.all_markets)
        else:
            d = calib.collect(markets.load_universe(), a.n_screen)       # cached: the same draw the screen used
        d = d[d.kind.isin(a.kinds.split(","))]
        bought = confirm.buy_all(d, a.n)
        if a.all_markets:
            bought = bought.merge(d[["market_id", "volume"]], on="market_id", how="left")
        return print(confirm.report(bought, a.name))
    if a.cmd == "favbid":
        from . import confirm, favbid
        d = confirm.all_settled_sports_markets(*a.all_markets)
        return print(favbid.report(favbid.run(favbid.candidates(d), a.n), a.name))
    if a.cmd == "favweekend":
        # One weekend of the resting-bid test, end to end and resumable: list every spread and total market, read
        # the opening books of a random draw, quote the favourites. Rules are frozen (README, "pre-registered").
        from . import confirm, favbid
        d = confirm.all_settled_sports_markets(a.start, a.end)
        d = d[d.kind.isin(["total", "spread"])]
        confirm.buy_all(d, a.markets)
        res = favbid.run(favbid.candidates(d), 10**9)
        print(favbid.report(res, f"{a.start}_{a.end}"))
        return print("WEEKEND DONE", a.start, a.end, "| favourites", len(res))
    if a.cmd == "rewards":
        # Liquidity rewards for quotes resting deep in the reward band, on the politics markets of the maker test.
        from . import rewards
        path = config.DATA / "rewards_politics.parquet"
        rw = pd.read_parquet(path) if path.exists() else rewards.settings(pd.read_parquet(config.DATA / "maker_politics_nov6_9.parquet").market_id.unique())
        rw.to_parquet(path)
        d = rewards.run(rw, markets.load_universe(), a.days)
        print(f"{len(d)} market-days, {rewards.SHARES:.0f} shares a side (${rewards.SHARES:.0f} of capital a market)")
        for f in rewards.FRACS:
            t = d[[f"fills_{f}", f"pnl_dumped_{f}", f"reward_lo_{f}", f"reward_hi_{f}"]].sum()
            print(f"resting {f:.2f} of the band out: fills {t.iloc[0]:.0f}, trading {t.iloc[1]:+.2f}, rewards {t.iloc[2]:.2f} to {t.iloc[3]:.2f}")
        return
    if a.cmd == "xvenue":
        from . import xvenue
        return print(xvenue.report(xvenue.run(a.start, a.end), a.name))
    if a.cmd == "crypto":
        from . import crypto
        return print(crypto.report(crypto.run(a.days), a.name))
    if a.cmd == "ladder":
        # Arbitrage across the lines of one game (arb.py, second half). Games are drawn at random within the named
        # leagues and EVERY line of a drawn game is scanned: nothing is chosen by how the market went on to trade.
        from . import arb, confirm, favbid
        d = confirm.all_settled_sports_markets(a.start, a.end)
        d = d[d.kind.isin(["total", "spread"]) & d.league.isin(a.leagues.split(","))].copy()
        line = d.question.str.extract(r"([+-]?\d+\.5)\)?\s*$")[0].astype(float)
        d["x"] = np.where(d.kind == "spread", -line, line)      # the first token wins when the margin or total exceeds x
        d["group"] = d.event_id + "|" + d.question.str.replace(r"[+-]?\d+\.5", "#", regex=True)
        d = d.dropna(subset=["x"]).drop_duplicates(["group", "x"])
        sizes = d.groupby("group").size()
        keys = sizes[sizes >= 2].sample(frac=1, random_state=7).index[: a.groups]

        def groups():
            for key in keys:
                g = d[d.group == key].sort_values("x")
                start = favbid._game_start(g.market_id.iloc[0])
                if start is not None:
                    yield key, start, g
        res = arb.scan_ladders(groups())
        res = res[res.group.isin(keys)]
        eps = pd.DataFrame([{"group": r.group, **ep} for r in res.itertuples() for ep in r.episodes])
        print(f"{len(res)} games-by-market-type scanned of {len(keys)} drawn; {int(res.lines_with_book.sum())} of {int(res.lines.sum())} "
              f"lines had a book; {int(res.pairs.sum()):,} pairs, {int(res.quoted_pair_seconds.sum()):,} quoted pair-seconds")
        if len(eps):
            cols = ["paper_profit"] + [c for c in eps.columns if c.startswith(("pnl_", "slow_pnl_"))]
            print(f"{len(eps)} episodes in {eps.group.nunique()} games; median {eps.seconds.median():.0f} s, median edge {eps.edge.median():.4f}, "
                  f"median size ${eps.usd.median():.2f}")
            print(eps[cols].sum().round(2).to_string())
            eps.to_parquet(config.DATA / f"ladder_{a.start}_{a.end}.parquet")
        else:
            print("no episode: no pair of lines ever cost less than $1 after fees")
        return
    if a.cmd == "pricecheck":
        from . import pricecheck
        return print(pricecheck.run(a.name))

    if a.cmd == "universe":
        df = markets.fetch_universe(a.start, a.end)
        print(len(df), "markets;", df.fee_type.value_counts().head(8).to_dict())
    elif a.cmd == "keyword":
        _save(signals.keyword_signals(archive.load_posts(), _matcher()), "signals_keyword")
    elif a.cmd == "jev-score":
        jobs = signals.jev_jobs(_posts(a.posts), _matcher(a.sports))[: a.max_posts]
        print(len(jobs), "posts have a candidate market;", jev.score_posts(jobs, a.budget_usd))
    elif a.cmd == "jev-signals" and a.sports:
        sig = signals.jev_signals(_posts(a.posts), _matcher(sports=True), source="jev_sports")
        if len(sig):
            sig["match_delay_s"] = _match_delays(sig, markets.load_universe())
        _save(sig, "signals_sports" if a.posts == "archive" else "signals_xsports")
    elif a.cmd == "jev-signals":
        posts, matcher = archive.load_posts(), _matcher()
        _save(signals.jev_signals(posts, matcher), "signals_jev")
        _save(signals.jev_signals(posts, matcher, strict_author=True), "signals_jev_strict")
    elif a.cmd == "simulate":
        sig = pd.read_parquet(config.DATA / f"signals_{a.name}.parquet")
        both = pd.concat([sig, signals.random_signals(sig, a.random_per_signal)], ignore_index=True)
        trades = sim.simulate(both)
        _save(trades, f"trades_{a.name}")
        print(report.write(trades, a.name))
    elif a.cmd == "hurdle":
        day = pd.Timestamp(a.day, tz="UTC")
        m = markets.load_universe()
        live = m[(m.created_at < day) & (m.closed_at.isna() | (m.closed_at > day + pd.Timedelta(days=1)))
                 & (m.fee_type == a.fee_type) & (m.outcome_a == "Yes")]
        # The most-traded markets (by lifetime volume, known only now): the cheapest books there are, so this is a
        # floor on trading costs, not an average. Fine for a hurdle; it would be a biased way to pick markets to trade.
        live = live.sort_values("volume_hindsight", ascending=False).head(a.markets)
        rng = np.random.default_rng(7)
        sig = pd.DataFrame([{"signal_id": f"hurdle:{r.market_id}:{side}:{i}", "source": "random", "token": tok, "side": side,
                             "t0": day + pd.Timedelta(seconds=float(rng.uniform(300, 86400 - 3600 - 120))),
                             "market_id": r.market_id, "event_id": r.event_id, "question": r.question, "fee_type": r.fee_type,
                             "fee_rate": r.fee_rate, "min_size": r.min_size, "impact_frac": np.nan}
                            for r in live.itertuples() for side, tok in (("yes", r.token_a), ("no", r.token_b))
                            for i in range(a.per_market // 2)])
        trades = sim.simulate(sig)
        name = f"hurdle_{a.day}_{a.fee_type}"
        _save(trades, f"trades_{name}")
        print(report.write(trades, name, note=f"Random-time round trips on {a.day} in the {a.markets} most-traded "
                           f"`{a.fee_type}` markets open that day. No news signal: this is what trading costs."))


if __name__ == "__main__":
    main()
