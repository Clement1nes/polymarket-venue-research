import numpy as np
import pandas as pd
import pytest

from polybt import archive, book, config, jev, signals, sim, stats
from polybt.markets import Matcher

S = book.SCALE
T0 = pd.Timestamp("2026-11-01 12:00:00", tz="UTC")
US = int(T0.value // 1000)


def l2(rows):
    """rows: (seconds after T0, is_snapshot, side, price, amount); recorder clock = exchange clock + 5 ms."""
    ts = [US + int(r[0] * 1e6) for r in rows]
    return (ts, [t + 5000 for t in ts], [r[1] for r in rows], [r[2] == "bid" for r in rows],
            [round(r[3] * S) for r in rows], [r[4] for r in rows])


def test_post_time_comes_from_the_id():
    # archived post x:2119088419213111572 was scored at 15:24:26Z and logged as 0.7 min old
    t = pd.Timestamp(archive.snowflake_ms(2119088419213111572), unit="ms", tz="UTC")
    assert pd.Timestamp("2026-11-07 15:23:30", tz="UTC") < t < pd.Timestamp("2026-11-07 15:24:26", tz="UTC")


def test_book_replay_never_shows_the_future_or_a_dead_book():
    data = l2([(0, True, "bid", .40, 100), (0, True, "ask", .50, 100), (0, True, "ask", .60, 50),
               (10, False, "ask", .50, 0),          # the 0.50 offer is pulled at +10 s
               (20, False, "bid", .55, 10),         # bid moves up
               (30, True, "bid", .58, 5), (30, True, "ask", .59, 5),   # full-book message replaces everything
               (40, False, "bid", .59, 1)])         # crossed: bid 0.59 against ask 0.59
    q = [US - 1, US + 5_000_000, US + 10_000_000, US + 25_000_000, US + 35_000_000, US + 45_000_000, US + 200_000_000]
    before, early, pulled, moved, replaced, crossed, dead = book.book_states(data, q)
    assert before is None                                   # nothing recorded yet
    assert early[1][0] == (round(.50 * S), 100)             # at +5 s the 0.50 offer is still there...
    assert pulled[1][0] == (round(.60 * S), 50)             # ...and gone exactly from +10 s
    assert moved[0][0] == (round(.55 * S), 10)
    assert replaced == ([(round(.58 * S), 5)], [(round(.59 * S), 5)])   # old levels did not survive the snapshot
    assert crossed is None and dead is None                 # crossed book, and a recording that ended >60 s ago


def test_fak_fills_only_recorded_size_under_the_limit():
    asks = [(round(.50 * S), 100), (round(.52 * S), 100), (round(.60 * S), 1000)]
    shares, cost, w = book.fak_buy(asks, 1000, round(.53 * S))
    assert shares == 200 and cost == pytest.approx(102)     # $898 of the order is killed, not filled at a guess
    assert w == pytest.approx(100 * .5 * .5 + 100 * .52 * .48)
    assert book.fak_buy(asks, 10, round(.49 * S))[0] == 0   # nothing on offer under the limit
    sold, proceeds, _ = book.fak_sell([(round(.40 * S), 30)], 50)
    assert sold == 30 and proceeds == pytest.approx(12)     # bids ran out: 20 shares stay unsold


def _signals(**over):
    return pd.DataFrame([{"signal_id": "s", "source": "test", "t0": T0, "token": "tok", "market_id": "m",
                          "event_id": "e", "fee_type": "politics_fees", "fee_rate": 0.04, "min_size": 5,
                          "impact_frac": np.nan, **over}])


def _run(rows, monkeypatch, **over):
    monkeypatch.setattr(book, "load_l2", lambda paths: l2(rows))
    return sim.simulate(_signals(**over), l2_paths=lambda *a: ["x"])


def test_trade_pnl_pays_spread_and_fees_on_both_legs(monkeypatch):
    rows = [(-60, True, "bid", .48, 1000), (-60, True, "ask", .50, 1000),
            (100, False, "bid", .55, 1000), (100, False, "ask", .50, 0), (100, False, "ask", .57, 1000),
            (5000, False, "bid", .55, 999)]  # keeps the recording alive past the last exit
    t = _run(rows, monkeypatch)
    r = t[(t.latency_s == 6) & (t.size_usd == 100) & (t.horizon_s == 300)].iloc[0]
    assert r.status == "ok" and r.shares == pytest.approx(200) and r.avg_px == pytest.approx(.50)
    # buy 200 @ 0.50 = 100, fee 0.04*200*.5*.5 = 2; sell 200 @ 0.55 = 110, fee 0.04*200*.55*.45 = 1.98
    assert r.pnl_net == pytest.approx(110 - 1.98 - 100 - 2)
    assert r.mid_move == pytest.approx(.56 - .49)
    # $10,000 wanted, only 1000 shares (= $500) were on offer at 0.50 and the 0.57 level is past the 0.53 limit
    big = t[(t.latency_s == 6) & (t.size_usd == 10000) & (t.horizon_s == 300)].iloc[0]
    assert big.cost == pytest.approx(500)


def test_late_order_cannot_buy_the_pre_news_price(monkeypatch):
    rows = [(-60, True, "bid", .48, 1000), (-60, True, "ask", .50, 1000),
            (4, False, "ask", .50, 0), (4, False, "ask", .90, 1000), (4, False, "bid", .88, 1000),  # repriced at +4 s
            (5000, False, "bid", .88, 999)]
    t = _run(rows, monkeypatch)
    by_latency = t[(t.size_usd == 100) & (t.horizon_s == 300)].set_index("latency_s").status
    assert by_latency[1] == "ok" and by_latency[3] == "ok"      # arrived before the reprice
    assert (by_latency[[6, 10, 20, 30, 60]] == "no_fill").all()  # arrived after it: killed, not filled at 0.50


def test_missing_data_is_reported_not_imputed(monkeypatch):
    t = sim.simulate(_signals(), l2_paths=lambda *a: [])
    assert (t.status == "no_data").all() and "pnl_net" not in t.columns
    s = stats.summarize(t)
    assert s.no_data.eq(1).all() and s.trades.eq(0).all()


def _markets():
    base = {"event_id": "e", "event_title": "", "token_a": "YES", "token_b": "NO", "fee_type": "politics_fees",
            "fee_rate": 0.04, "min_size": 5}
    return pd.DataFrame([
        {**base, "market_id": "open", "question": "Will Zorblatt win the Ruritania election?",
         "created_at": T0 - pd.Timedelta(days=9), "closed_at": pd.NaT},
        {**base, "market_id": "later", "question": "Will Zorblatt resign after the Ruritania election?",
         "created_at": T0 + pd.Timedelta(hours=1), "closed_at": pd.NaT},
        {**base, "market_id": "closed", "question": "Will Zorblatt win the Ruritania primary election?",
         "created_at": T0 - pd.Timedelta(days=9), "closed_at": T0 - pd.Timedelta(hours=1)},
    ]).assign(created_at=lambda d: pd.to_datetime(d.created_at, utc=True), closed_at=lambda d: pd.to_datetime(d.closed_at, utc=True))


def _posts(*texts, gap_s=60):
    return pd.DataFrame([{"post_id": i, "t_post": T0 + pd.Timedelta(seconds=i * gap_s), "text": x, "handle": "@wire",
                          "author_name": "Wire", "followers": 10} for i, x in enumerate(texts)])


def test_only_markets_open_at_post_time_are_matched():
    m = Matcher(_markets())
    ids = [m.m.market_id[i] for i, _ in m.candidates("BREAKING: Zorblatt wins Ruritania election", T0)]
    assert ids == ["open"]  # not the market created an hour later, not the one already closed


def test_keyword_baseline_and_cooldown():
    m = Matcher(_markets())
    posts = _posts("BREAKING: Zorblatt wins Ruritania election", "JUST IN: Zorblatt wins Ruritania election, again",
                   "Zorblatt wins Ruritania election", "BREAKING: Zorblatt concedes Ruritania election")
    sig = signals.keyword_signals(posts, m)
    assert list(sig.post_id) == [0, 3] and list(sig.token) == ["YES", "NO"]  # repeat within the hour and no-'breaking' post dropped


def _answers(**over):
    a = {"reports_event": .9, "stated_as_fact": .9, "presented_as_new": .9, "reliable_author": .9, "satire": .05,
         "m0_about": .95, "m0_yes": .9, "m0_no": .05, "m0_settled": .2, **over}
    out = {k: {"type": "noul", "noul": v} for k, v in a.items() if k != "impact"}
    out["m0_impact"] = {"type": "score", "probabilities": over.get("impact", {"0": 0, "1": 0, "2": .2, "3": .6, "4": .2})}
    return out


@pytest.mark.parametrize("over,expect", [
    ({}, "YES"),
    ({"m0_yes": .05, "m0_no": .9}, "NO"),
    ({"m0_yes": .9, "m0_no": .9}, None),            # both directions claimed: no trade
    ({"m0_yes": .5}, None),                         # unsettled direction: no trade
    ({"stated_as_fact": .4}, None),                 # hedged report
    ({"satire": .8}, None),
    ({"m0_about": .5}, None),                       # shares a name with the market, not clearly about it
    ({"impact": {"0": .1, "1": .5, "2": .3, "3": .1, "4": 0}}, None),   # real but small news
])
def test_jev_truth_table(over, expect):
    m = Matcher(_markets())
    posts = _posts("Zorblatt wins Ruritania election")
    post, _, qs = signals.jev_jobs(posts, m)[0]
    cache = {jev._key(*jev.build_request(post, qs)): {"answers": _answers(**over)}}
    sig = signals.jev_signals(posts, m, cache)
    assert (sig.token.iloc[0] if len(sig) else None) == expect
    assert len(signals.jev_signals(posts, m, {})) == 0  # an unscored post yields nothing, never a default


def test_strict_variant_also_needs_a_reliable_author():
    m = Matcher(_markets())
    posts = _posts("Zorblatt wins Ruritania election")
    post, _, qs = signals.jev_jobs(posts, m)[0]
    cache = {jev._key(*jev.build_request(post, qs)): {"answers": _answers(reliable_author=.2)}}
    assert len(signals.jev_signals(posts, m, cache)) == 1
    assert len(signals.jev_signals(posts, m, cache, strict_author=True)) == 0


def test_random_baseline_avoids_the_news_window():
    like = _signals(question="q", side="yes", post_id=1, text="")
    r = signals.random_signals(like, per_signal=50)
    assert len(r) == 50 and ((r.t0 - T0).abs() >= pd.Timedelta(hours=1)).all() and (r.t0.dt.floor("D") == T0.floor("D")).all()


def test_no_order_into_a_wide_or_bidless_book(monkeypatch):
    wide = [(-60, True, "bid", .07, 1000), (-60, True, "ask", .97, 1000), (5000, False, "bid", .07, 999)]
    assert (_run(wide, monkeypatch).status == "wide_spread").all()
    bidless = [(-60, True, "ask", .001, 1000), (5000, False, "ask", .001, 999)]
    assert (_run(bidless, monkeypatch).status == "wide_spread").all()


def _sports_markets():
    return pd.DataFrame([{"market_id": "g", "question": "Spread: Heat (-11.5)", "event_id": "e", "event_title": "Heat vs. Kings",
                          "outcome_a": "Heat", "outcome_b": "Kings", "token_a": "HEAT", "token_b": "KINGS",
                          "fee_type": "sports_fees_v3", "fee_rate": 0.05, "min_size": 5,
                          "created_at": pd.Timestamp(T0 - pd.Timedelta(days=2)), "closed_at": pd.NaT}]
                        ).assign(closed_at=lambda d: pd.to_datetime(d.closed_at, utc=True))


def test_sports_wording_names_both_outcomes_and_maps_them_to_tokens():
    m = Matcher(_sports_markets())
    posts = _posts("Heat lead Kings by 30 at the half")
    post, _, specs = signals.jev_jobs(posts, m)[0]
    _, questions = jev.build_request(post, specs)
    assert '"Spread: Heat (-11.5)" in "Heat vs. Kings"' in questions["m0_about"][0]
    assert 'make "Heat" more likely' in questions["m0_yes"][0] and 'make "Kings" more likely' in questions["m0_no"][0]
    key = jev._key(*jev.build_request(post, specs))
    for over, token in (({}, "HEAT"), ({"m0_yes": .05, "m0_no": .9}, "KINGS")):
        sig = signals.jev_signals(posts, m, {key: {"answers": _answers(**over)}}, source="jev_sports")
        assert list(sig.token) == [token] and sig.source.iloc[0] == "jev_sports"


def test_yes_no_wording_is_unchanged_so_cached_answers_stay_valid():
    assert jev.market_questions("Will X win?")["yes"][0] == \
        'Does the news in `post.text` make it more likely that this prediction market resolves Yes: "Will X win?"?'


def test_a_signals_own_match_delay_overrides_the_worst_case(monkeypatch):
    rows = [(-60, True, "bid", .48, 1000), (-60, True, "ask", .50, 1000),
            (7.5, False, "ask", .50, 0), (7.5, False, "ask", .90, 1000), (5000, False, "bid", .48, 999)]  # repriced at +7.5 s
    fills = lambda **over: _run(rows, monkeypatch, fee_type="sports_fees_v3", **over).query(
        "latency_s == 6 and size_usd == 100 and horizon_s == 300").status.iloc[0]
    assert fills(match_delay_s=1.0) == "ok"       # 6 s + the market's 1 s hold arrives at +7 s, before the reprice
    assert fills() == "no_fill"                   # no delay known: 6 s + the 3 s worst case arrives after it


def test_x_pull_walks_back_in_time_within_budget(monkeypatch, tmp_path):
    from polybt import xpull
    monkeypatch.setattr(xpull, "STORE", tmp_path / "xposts.jsonl")
    monkeypatch.setattr(xpull, "STATE", tmp_path / "state.json")
    sid = lambda sec: ((int((T0 + pd.Timedelta(seconds=sec)).timestamp() * 1000) - archive.TWITTER_EPOCH_MS) << 22)
    tweet = lambda sec, **kw: {"id": str(sid(sec)), "text": f"post at {sec}", "author": {"userName": "wire", "name": "Wire", "followers": 9}, **kw}
    feed = [tweet(500), tweet(400, quoted_tweet={"text": "old news", "author": {"userName": "other"}}),
            tweet(300, retweeted_tweet={"id": "1"}), tweet(200), tweet(100)]
    calls = []

    def fake_get(path, **p):
        until = int(p["query"].split("until_time:")[1])
        calls.append(until)
        return {"tweets": [t for t in feed if archive.snowflake_ms(int(t["id"])) // 1000 < until][:2]}  # 2 a page, newest first

    monkeypatch.setattr(xpull, "_get", fake_get)  # replaces the throttled network call
    res = xpull.pull(["@wire"], T0, T0 + pd.Timedelta(seconds=600), budget_usd=1)
    assert res["added"] == {"wire": 5} and not res["stopped_on_budget"] and calls == sorted(calls, reverse=True)
    df = xpull.load()
    assert list(df.text) == ["post at 100", "post at 200", "post at 400 [quoting @other: old news]", "post at 500"]  # retweet dropped
    assert (df.t_post.diff().dropna() > pd.Timedelta(0)).all() and df.handle.eq("@wire").all()
    n = len(calls)
    assert xpull.pull(["wire"], T0, T0 + pd.Timedelta(seconds=600), budget_usd=1)["added"] == {"wire": 0}
    assert len(calls) == n  # a finished account is not queried (or paid for) again
    assert xpull.pull(["other"], T0, T0 + pd.Timedelta(seconds=600), budget_usd=0) == {"spent_usd": 0.0, "added": {"other": 0}, "stopped_on_budget": True}


def test_score_changes_become_typed_events():
    from polybt import gamefeed
    feed = pd.DataFrame([{"t": T0 + pd.Timedelta(seconds=s), "game_id": g, "league": lg, "score": sc, "period": "Q1", "elapsed": ""}
                         for g, lg, s, sc in [
        ("n", "nfl", 0, "0-0"), ("n", "nfl", 10, "0-6"), ("n", "nfl", 20, "0-7"),      # touchdown, then the extra point
        ("n", "nfl", 30, "3-7"), ("n", "nfl", 40, "10-7"), ("n", "nfl", 50, "10-6"),    # field goal, go-ahead TD, a correction
        ("s", "epl", 0, "0-0"), ("s", "epl", 10, "1-0"), ("s", "epl", 20, "1-1"), ("s", "epl", 30, "1-1"),
        ("b", "nba", 0, "0-0"), ("b", "nba", 10, "2-0"), ("x", "epl", 0, "first half")]])
    e = gamefeed.score_events(feed)
    got = [(r.game_id, r.kind, r.effect, r.side, r.points) for r in e.sort_values(["game_id", "t"]).itertuples()]
    assert got == [("n", "touchdown", "go_ahead", 1, 6), ("n", "field_goal", "cuts_deficit", 0, 3),
                   ("n", "touchdown", "go_ahead", 0, 7), ("s", "goal", "go_ahead", 0, 1), ("s", "goal", "equaliser", 1, 1)]
    games = pd.DataFrame([{"game_id": "s", "event_id": "e", "title": "A vs. B", "market_0": "m0", "token_0": "TA", "market_1": "m1",
                           "token_1": "TB", "fee_type": "sports_fees_v3", "fee_rate": .05, "min_size": 5}])
    sig = gamefeed.event_signals(e, games)
    first = sig[sig.t0 == T0 + pd.Timedelta(seconds=10)].set_index("how").token
    assert first["follow"] == "TA" and first["fade"] == "TB" and len(sig) == 4  # the game with no market yields nothing


def test_every_module_imports():
    import polybt.run, polybt.pricecheck, polybt.latency, polybt.gamefeed, polybt.xpull, polybt.report  # noqa: F401


def test_arbitrage_scan_prices_bundles_and_legging_risk():
    from polybt import arb
    n = 200
    top = np.zeros((3, 4, n))                      # three outcomes; rows: ask, ask size, bid, bid size
    top[:, 0], top[:, 1], top[:, 2], top[:, 3] = 0.35, 100, 0.32, 100   # asks sum to 1.05: no arbitrage
    top[0, 0, 50:53] = 0.25                        # one stale offer: asks sum to 0.95 for three seconds
    rate = np.zeros(3)
    b = arb.bundles(top, rate)["all_yes"]
    assert b["edge"][49] == pytest.approx(-0.05) and b["edge"][50] == pytest.approx(0.05)
    ep, = arb.episodes(b, rate)
    assert ep["start"] == 50 and ep["seconds"] == 3 and ep["shares"] == pytest.approx(100)
    assert ep["paper_profit"] == pytest.approx(5.0)
    assert ep["pnl_0s"] == pytest.approx(5.0) and ep["pnl_1s"] == pytest.approx(5.0)   # still there one second later
    # at 3 s the stale offer is gone: that leg misses, the two that filled are sold back at the 0.32 bid
    assert ep["sets_3s"] == 0 and ep["stray_3s"] == pytest.approx(200) and ep["pnl_3s"] == pytest.approx(200 * (0.32 - 0.35))
    # fees eat into it: at 7% * p * (1 - p) the three legs cost 4.5c of the 5c, and at 10% (6.4c) nothing is left
    assert arb.bundles(top, np.full(3, 0.07))["all_yes"]["edge"][50] == pytest.approx(0.05 - 0.07 * (0.25 * 0.75 + 2 * 0.35 * 0.65))
    assert not arb.episodes(arb.bundles(top, np.full(3, 0.10))["all_yes"], np.full(3, 0.10))
    # the mirror bundle: Yes bids summing to over $1 means the three No shares cost under the $2 they pay
    top[:, 2] = 0.36
    no = arb.bundles(top, rate)["all_no"]
    assert no["pay"] == 2.0 and no["edge"][10] == pytest.approx(3 * 0.36 - 1)
    assert np.isnan(arb.bundles(np.where(np.arange(n) == 7, np.nan, top), rate)["all_yes"]["edge"][7])  # a missing quote is not an arbitrage


def test_markout_is_the_makers_gain_net_of_adverse_selection():
    from polybt import markout
    tr = pd.DataFrame({"token": ["a", "a", "b"], "side": [1, -1, 1], "price": [.52, .48, .52], "shares": [100, 100, 200],
                       "mid_pre": [.50, .50, .50], "fee_rate": .04, "rebate_rate": .25, "k": "x",
                       **{f"mid_{h}": [.50, .50, .56] for h in markout.HORIZONS_S}})
    s = markout.summarize(tr, ["k"]).iloc[0]
    assert s.eff_spread_c == pytest.approx(2.0)                      # every taker paid 2c over the mid
    # tokens a: price stayed, makers keep 2c on 200 shares; token b: price ran to 0.56, the maker who sold at 0.52 is down 4c on 200
    assert s.markout_300s_c == pytest.approx((2 * 200 - 4 * 200) / 400)
    assert s.tokens_positive_300s == pytest.approx(0.5)
    assert s.maker_rebate_c == pytest.approx(100 * .25 * .04 * np.average([.52 * .48, .48 * .52, .52 * .48], weights=[100, 100, 200]))


def test_book_view_gives_the_same_tops_without_keeping_ladders():
    data = l2([(0, True, "bid", .40, 100), (0, True, "ask", .50, 70), (0, True, "ask", .60, 50), (10, False, "ask", .50, 0)])
    q = [US - 1, US + 5_000_000, US + 12_000_000]
    full = book.book_states(data, q)
    tops = book.book_states(data, q, view=lambda bids, asks: (max(bids), min(asks), asks[min(asks)]))
    assert tops[0] is None and full[0] is None
    assert [(f[0][0][0], f[1][0][0], f[1][0][1]) for f in full[1:]] == tops[1:]


def _maker_day(trades, bid=.48, ask=.52, depth=100.0, n=20, move_at=None):
    from polybt import maker
    grid = US + np.arange(n) * 10**6
    top = np.zeros((4, n)); top[0], top[1], top[2], top[3] = ask, depth, bid, depth
    if move_at is not None:
        top[0, move_at:], top[2, move_at:] = ask - .10, bid - .10      # the market drops 10c
    tr = pd.DataFrame(trades, columns=["ts", "side", "price", "shares"])
    tr["ts"] = US + (tr.ts * 1e6).astype("int64")
    return maker.simulate(top, grid, tr, fee_rate=0.04, rebate_rate=0.25)


def test_maker_waits_behind_the_queue_and_earns_the_spread_only_when_both_sides_trade():
    # our orders join at second 0 behind 100 shares on each side; quote size is $100 / 0.50 = 200 shares
    assert _maker_day([(1.5, -1, .48, 60)])["fills"] == 0                       # 60 sold into the bid: still 40 ahead of us
    r = _maker_day([(1.5, -1, .48, 60), (2.5, -1, .48, 90)])
    assert r["fills"] == 1 and r["volume_usd"] == pytest.approx(50 * .48)       # 150 traded, 100 were ahead: we get 50
    both = _maker_day([(1.5, -1, .48, 300), (2.5, 1, .52, 300)])                # 200 bought at 0.48, then 200 sold at 0.52
    assert both["pnl_mid"] == pytest.approx(200 * .04) and both["end_pos_usd"] == 0
    assert both["rebate"] == pytest.approx(.25 * .04 * 200 * (.48 * .52 + .52 * .48))


def test_maker_is_run_over_by_a_move_and_the_cap_limits_it():
    # the market gaps down 10c at second 5 and a sale prints through our stale 0.48 bid just before we re-price
    r = _maker_day([(4.5, -1, .38, 5000)], move_at=5)
    assert r["pnl_mid"] == pytest.approx(200 * (.40 - .48))                     # bought 200 at 0.48, now worth the 0.40 mid
    assert r["pnl_dumped"] == pytest.approx(200 * (.38 - .48) - 200 * .04 * .38 * .62)   # sold at the 0.38 bid, fee paid
    # sellers keep coming: we re-join the lower bid each time until the cap of three quotes stops the buying
    many = _maker_day([(4.5, -1, .38, 5000)] + [(s + .5, -1, .38, 5000) for s in range(6, 18, 2)], move_at=5)
    assert many["fills"] == 4 and many["max_pos_usd"] <= 4 * 100                # one quote can overshoot the cap, no more
    assert _maker_day([(1.5, -1, .48, 300)], bid=np.nan)["fills"] == 0          # no two-sided book: no quotes, no fills


def test_sweeps_merge_a_burst_and_large_ones_become_buy_signals(monkeypatch):
    from polybt import flow, maker
    tape = pd.DataFrame({"ts": [US, US + 200_000, US + 400_000, US + 5_000_000, US + 9_000_000],
                         "side": [1, 1, 1, -1, 1], "price": [.50, .51, .52, .40, .50], "shares": [2000, 2000, 2000, 30000, 100]})
    sw = flow.sweeps(tape)
    assert list(sw.usd.round(0)) == [3060, 12000, 50] and list(sw.side) == [1, -1, 1]     # three prints in 0.4 s are one sweep
    monkeypatch.setattr(maker, "tape", lambda a, b, day: tape)
    m = pd.DataFrame([{"market_id": "m", "question": "q", "token_a": "YES", "token_b": "NO", "event_id": "e",
                       "fee_type": "politics_fees", "fee_rate": .04, "min_size": 5}])
    sig = flow.signals(m, ["2026-11-01"]).sort_values("t0")
    # $3,060 of buying -> buy YES; $12,000 of selling -> buy NO; the $50 print is the control
    assert list(zip(sig.source.str[0], sig.token)) == [("b", "YES"), ("a", "NO"), ("c", "YES")]


def test_calibration_counts_both_tokens_and_measures_the_gap():
    from polybt import calib
    d = pd.DataFrame({"event_id": [f"e{i}" for i in range(10)], "market_id": [f"m{i}" for i in range(10)], "kind": "winner",
                      "league": "nfl", "fee_rate": .05, "p0": [.9] * 10, "final": [.999] * 9 + [.001]})
    d.loc[len(d)] = ["e10", "m10", "winner", "nfl", .05, .9, .5]      # never settled to 0 or 1: left out
    d.loc[len(d)] = ["e11", "m11", "winner", "nfl", .05, None, .999]  # no price before the game: left out
    o = calib.observations(d)
    assert len(o) == 20                                               # ten markets, each token and its complement
    t = calib.table(o).set_index("band")
    fav, dog = t.loc["(0.8, 0.9]"], t.loc["(0.05, 0.1]"]
    assert fav.win_rate == pytest.approx(.9) and fav.edge_c == pytest.approx(0, abs=1e-9)     # priced 90c, won 9 of 10
    assert dog.win_rate == pytest.approx(.1) and fav.fee_c == pytest.approx(100 * .05 * .9 * .1)


def test_confirmation_reads_only_the_first_book_message_and_prices_a_buy():
    from polybt import confirm
    day = pd.Timestamp("2026-11-08", tz="UTC")
    ts = int(day.timestamp() * 1e6) + 300_000
    lines = [f"polymarket,tok,{ts},{ts + 5},true,ask,0.30,50", f"polymarket,tok,{ts},{ts + 5},true,ask,0.32,500",
             f"polymarket,tok,{ts},{ts + 5},true,bid,0.27,80", f"polymarket,tok,{ts + 9},{ts + 99},false,ask,0.30,0"]
    bids, asks, age = confirm.parse_first_message(lines, day)
    assert asks == [(3000, 50.0), (3200, 500.0)] and bids == [(2700, 80.0)] and age == pytest.approx(0.3)
    assert confirm.parse_first_message(["polymarket,tok,1,2,false,ask,0.3,1"], day) is None      # no opening book: nothing to buy
    c = pd.DataFrame({"event_id": ["e1", "e2", "e3", "e4", "e5"], "kind": "total", "ask": .30, "cost": 100.0, "fee": 1.0,
                      "shares": 100 / .30, "won": [1, 0, 0, 1, 0], "pnl": [100 / .30 - 101, -101, -101, 100 / .30 - 101, -101]})
    row = confirm.table(c, ["kind"]).iloc[0]
    assert row.win_rate == pytest.approx(.4) and row["return"] == pytest.approx((2 * (100 / .30) - 505) / 500)   # won 40% at 30c: +32%


def test_one_sided_maker_only_buys_and_stops_at_one_quote():
    from polybt import maker
    n = 30
    grid = US + np.arange(n) * 10**6
    top = np.zeros((4, n)); top[0], top[1], top[2], top[3] = .86, 100.0, .84, 100.0
    tr = pd.DataFrame({"ts": US + np.array([2.5, 4.5, 6.5, 8.5]) * 1e6, "side": [-1, 1, -1, -1], "price": [.84, .86, .84, .84],
                       "shares": [5000.0] * 4}).astype({"ts": "int64"})
    r = maker.simulate(top, grid, tr, fee_rate=.05, rebate_rate=.15, sides=(+1,), cap_quotes=1)
    shares = 100 / .85                       # one $100 quote at the 0.85 mid
    assert r["fills"] == 1 and r["pos"] == pytest.approx(shares) and r["cash"] == pytest.approx(-shares * .84)
    # the taker BUY at 0.86 found no sell order of ours, and after one fill the cap stops further buying


def test_ladder_bundle_buys_the_easy_line_and_sells_the_hard_one():
    from polybt import arb
    top = np.zeros((2, 4, 100))                    # rows: Over 2.5, Over 3.5; columns: ask, ask size, bid, bid size
    top[0, 0], top[0, 1], top[0, 2], top[0, 3] = 0.60, 50, 0.58, 50
    top[1, 0], top[1, 1], top[1, 2], top[1, 3] = 0.40, 80, 0.38, 80
    b, rate = arb.ladder_bundle(top, np.zeros(2), 0, 1)
    assert b["edge"][0] == pytest.approx(1 - 0.60 - 0.62)      # Over 2.5 at 0.60 + Under 3.5 at 1 - 0.38: no arbitrage
    top[1, 2, 10:12] = 0.65                        # a stale bid on Over 3.5 ABOVE the offer of Over 2.5
    b, rate = arb.ladder_bundle(top, np.zeros(2), 0, 1)
    assert b["edge"][10] == pytest.approx(0.05) and b["size"][:, 10].tolist() == [50, 80]
    ep, = arb.episodes(b, rate)
    assert ep["seconds"] == 2 and ep["shares"] == pytest.approx(50) and ep["paper_profit"] == pytest.approx(2.5)


def test_liquidity_reward_share_of_a_resting_quote():
    from polybt import book, rewards
    S = book.SCALE
    view = rewards.share_view(max_spread_c=4.0, min_size=50, quote_usd=100)
    # mid 0.50, best bid 0.49 and offer 0.51 hold 1,000 shares each; a far bid at 0.40 is outside the 4c band
    lo, hi, mid = view({round(.49 * S): 1000, round(.40 * S): 9999}, {round(.51 * S): 1000})
    assert mid == pytest.approx(0.5)
    w = (3 / 4) ** 2                               # an order 1c from the mid of a 4c band scores 9/16 of its size
    assert lo == pytest.approx(200 * w / (200 * w + 1000 * w))     # our 200 shares a side against 1,000 a side
    assert hi == pytest.approx(200 * w / (200 * w + 1000 * w / 3))
    # below 10c a quote must be two-sided, and an order under the minimum size scores nothing
    lo, hi, mid = view({round(.04 * S): 5000}, {round(.06 * S): 20})
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)  # the 20-share offer does not count: we are alone
    assert rewards.share_view(4.0, 5000, 100)({round(.49 * S): 1000}, {round(.51 * S): 1000})[0] == 0.0


def test_deep_quote_is_filled_only_when_a_trade_reaches_it():
    from polybt import rewards
    grid = np.arange(0, 100) * 10**6
    top = np.zeros((4, 100))
    top[0], top[2] = 0.51, 0.49                    # mid 0.50 all day: our bid rests at 0.47, our offer at 0.53
    trades = pd.DataFrame({"ts": [10_500_000, 20_500_000, 20_600_000, 30_500_000], "side": [-1, -1, -1, 1],
                           "price": [0.49, 0.46, 0.45, 0.53], "shares": [50, 500, 500, 10]})
    r = rewards.deep_quote_day(top, grid, trades, offset=0.03, shares=200)
    # the sale at 0.49 never reaches us; the sweep to 0.46 fills the bid once (not twice in one second); the
    # purchase at 0.53 fills the offer: bought 200 at 0.47, sold 200 at 0.53
    assert r["fills"] == 2 and r["pos"] == 0 and r["pnl_mid"] == pytest.approx(200 * 0.06)
    one = rewards.deep_quote_day(top, grid, trades.iloc[:3], offset=0.03, shares=200, fee_rate=0.05)
    assert one["pos"] == 200 and one["pnl_mid"] == pytest.approx(200 * 0.03)       # valued at the 0.50 mid
    assert one["pnl_dumped"] == pytest.approx(200 * (0.49 - 0.47) - 200 * 0.05 * 0.49 * 0.51)
    # sitting half the band out scores a quarter of the size
    S = 10_000
    lo, hi, mid = rewards.share_view(4.0, 50, deep=(0.5, 200))({round(.49 * S): 1000}, {round(.51 * S): 1000})
    assert lo == pytest.approx(200 * .25 / (200 * .25 + 1000 * (3 / 4) ** 2))


def test_cross_venue_edge_and_matching():
    from polybt import xvenue
    # Polymarket: team 0 offered at 0.40 (bid 0.38). Kalshi: team 1 offered at 0.55, team 0 bid 0.42 / offered 0.44.
    k0 = pd.DataFrame({"bid": [0.42], "ask": [0.44]}, index=[60])
    k1 = pd.DataFrame({"bid": [0.53], "ask": [0.55]}, index=[60])
    e = xvenue.edges(np.array([[0.40], [300.0], [0.38], [200.0]]), k0, k1, fee_rate=0.05).iloc[0]
    fee = lambda p, r: r * p * (1 - p)
    # team 0 on Polymarket + team 1 on Kalshi (0.55 as Yes; No on team 0 would cost 1 - 0.42 = 0.58)
    assert e.edge_pm0 == pytest.approx(1 - 0.40 - fee(0.40, 0.05) - 0.55 - fee(0.55, 0.07)) and e.pm0_shares == 300
    # team 1 on Polymarket costs 1 - 0.38; team 0 on Kalshi 0.44 (No on team 1 would cost 0.47): dearer than $1
    assert e.edge_pm1 == pytest.approx(1 - 0.62 - fee(0.62, 0.05) - 0.44 - fee(0.44, 0.07)) and e.edge_pm1 < 0
    pm = pd.DataFrame([{"league": "nhl", "date": "2026-11-14", "abbr": ["nsh", "las"], "market_id": "1", "final_0": 1.0}])
    ks = pd.DataFrame([{"league": "nhl", "date": "2026-11-14", "event": "E", "ticker": "E-VGK", "team": "vgk", "won": False},
                       {"league": "nhl", "date": "2026-11-14", "event": "E", "ticker": "E-NSH", "team": "nsh", "won": True},
                       {"league": "nhl", "date": "2026-11-14", "event": "F", "ticker": "F-NYR", "team": "nyr", "won": True},
                       {"league": "nhl", "date": "2026-11-14", "event": "F", "ticker": "F-LA", "team": "la", "won": False}])
    assert xvenue._sim("las", "vgk") == 0 and xvenue._sim("las", "la") == 0.9
    assert len(xvenue.match(pm, ks)) == 0          # Vegas is "las" on one venue and "vgk" on the other: left out, not guessed
    ks.loc[0, ["ticker", "team"]] = ["E-LAS", "las"]
    m = xvenue.match(pm, ks).iloc[0]
    assert (m.k_ticker_0, m.k_ticker_1) == ("E-NSH", "E-LAS")
    pm.loc[0, "final_0"] = 0.0                     # the venues disagree on the winner: not the same game
    assert len(xvenue.match(pm, ks)) == 0


def test_fifteen_minute_bitcoin_fair_value_and_orders():
    from polybt import crypto
    vol = np.full(961, 1e-4)                       # 60 s before the start, then the 900 s of the window
    flat = crypto.fair_up(np.full(961, 100_000.0), vol)
    assert len(flat) == 901 and np.isnan(flat[0]) and np.isnan(flat[900]) and flat[450] == pytest.approx(0.5)
    up = crypto.fair_up(np.r_[np.full(61, 100_000.0), np.full(900, 100_300.0)], vol)   # 0.3% above the start throughout
    # with 14 minutes left a 0.3% lead is far from safe; it firms up as time runs out, and in the last minute fast
    assert 0.8 < up[60] < up[450] < up[839] < up[899] and up[899] > 0.999999
    sd = 100_300 * 1e-4 * np.sqrt(900 - 450 - 40)
    assert up[450] == pytest.approx(float(crypto._phi(300 / sd)))
    # the last minute is an average: a late drop below the start cannot undo 50 s already banked far above it
    late = np.r_[np.full(61, 100_000.0), np.full(890, 100_300.0), np.full(10, 99_990.0)]
    assert crypto.fair_up(late, vol)[895] > 0.999 and crypto.fair_up(late, vol)[450] == pytest.approx(up[450])
    # orders: fair 0.70 all window; the Up offer is 0.60 for seconds 100-102 only, otherwise 0.75
    fair, top = np.full(901, 0.70), np.zeros((4, 901))
    top[0], top[1], top[2], top[3] = 0.75, 500, 0.73, 500
    top[0, 100:103] = 0.60
    one, = crypto.trade_market(fair, top, 0.07, True, latency=1)
    fee = 0.07 * 0.6 * 0.4
    assert one["side"] == "up" and one["second"] == 100 and one["filled"] and one["shares"] == pytest.approx(100 / 0.6)
    assert one["pnl"] == pytest.approx(100 / 0.6 * (1 - 0.6 - fee))
    late, = crypto.trade_market(fair, top, 0.07, True, latency=6)            # the cheap offer is gone when the order lands
    assert not late["filled"] and late["pnl"] == 0
    assert crypto.trade_market(fair, top, 0.07, False, latency=1)[0]["pnl"] == pytest.approx(-100 / 0.6 * (0.6 + fee))


def test_wallet_ranking_scores_and_groups():
    from polybt import wallets
    m = pd.DataFrame([{"market_id": "m1", "event_id": "e1", "token_a": "A", "token_b": "B", "final": 1.0},
                      {"market_id": "m2", "event_id": "e2", "token_a": "C", "token_b": "D", "final": 0.5}])   # e2 did not settle 0/1
    pay = wallets.payouts(m)
    assert pay == {"A": (1.0, "e1", "m1"), "B": (0.0, "e1", "m1")}
    totals = {"w": [0.0, 0.0, 0, 0, 0.0]}
    wallets.fold({("w", "e1"): [40.0, 60.0, 2], ("w", "e9"): [50.0, -50.0, 1]}, totals)
    assert totals["w"] == [90.0, 10.0, 3, 2, 60.0 ** 2 + 50.0 ** 2]
    # 300 eligible wallets with scores 0..299, and one with too few events: top and bottom hundred, a random hundred between
    rank = pd.DataFrame({"wallet": [f"w{i}" for i in range(301)], "cost": 5000.0, "pnl": 1.0, "buys": 50,
                         "events": [20] * 300 + [3], "score": list(range(300)) + [999.0]})
    g = wallets.groups(rank)
    assert len(g) == 300 and g.group.value_counts().to_dict() == {"proven": 100, "worst": 100, "random": 100}
    assert g[g.group == "proven"].score.min() == 200 and g[g.group == "worst"].score.max() == 99


def test_lead_lag_pairs_and_trades():
    from polybt import leadlag
    m = pd.DataFrame([{"market_id": "1", "question": "Will J.D. Vance win the 2028 Republican presidential nomination?", "token_a": "N", "fee_rate": 0.0},
                      {"market_id": "2", "question": "Will JD Vance win the 2028 US Presidential Election?", "token_a": "P", "fee_rate": 0.0},
                      {"market_id": "3", "question": "Will Gavin Newsom win the 2028 Democratic presidential nomination?", "token_a": "X", "fee_rate": 0.0}])
    p = leadlag.pairs(m)
    assert len(p) == 1 and p.iloc[0].token_a_nom == "N" and p.iloc[0].token_a_pres == "P"      # the two spellings are one person
    n = 5000
    lead, lag = np.zeros((4, n)), np.zeros((4, n))
    lead[0], lead[2] = 0.41, 0.39
    lead[0, 100:], lead[2, 100:] = 0.44, 0.42          # the leader jumps 3c at second 100
    lag[0], lag[1], lag[2], lag[3] = 0.21, 1000, 0.19, 1000
    lag[0, 130:], lag[2, 130:] = 0.23, 0.21            # the follower catches up 30 s later
    t = pd.DataFrame(leadlag.lead_lag_trades(lead, lag, 0.0))
    assert set(t.second) == {100} and set(t.latency_s) == {1, 3, 6} and (t.direction == 1).all()   # one signal, then the cooldown
    assert t.pnl_300s.iloc[0] == pytest.approx(100 / 0.21 * (0.21 - 0.21))       # bought at 0.21, sold at the new 0.21 bid: flat
    lag[2, 130:] = 0.225
    assert leadlag.lead_lag_trades(lead, lag, 0.0)[0]["pnl_300s"] == pytest.approx(100 / 0.21 * 0.015)


def test_weather_station_reports_settle_brackets():
    from polybt import book, metar
    icao, day0 = metar.station_of("... published here:\nhttps://aviationweather.gov/api/data/metar?ids=RKSI&format=raw&date=2026-10-25T18:00:00Z&hours=30")
    assert icao == "RKSI" and day0 == pd.Timestamp("2026-10-24T15:00:00Z")          # 25 Oct in Seoul starts at 15:00 UTC the day before
    obs = metar.parse_reports(["2026-11-05 00:00", "2026-11-05 00:30", "2026-11-05 00:40", "2026-11-05 01:00"],
                              ["RKSI 050000Z 01004KT CAVOK 13/08 Q1015 NOSIG", "RKSI 050030Z 01005KT CAVOK 15/08 Q1015",
                               "SPECI RKSI 050040Z 01005KT CAVOK 19/08 Q1015", "RKSI 050100Z 36004KT CAVOK M02/M07 Q1014"])
    assert obs.temp.tolist() == [13, 15, -2]                                        # the special report does not count
    q = "Will the highest temperature in Seoul (Incheon) be {} on November 5?"
    br = [metar.bracket_of(q.format(x)) for x in ("12°C or below", "13°C", "14°C", "15°C", "16°C or higher")]
    assert br == [("below", 12), ("exact", 13), ("exact", 14), ("exact", 15), ("above", 16)]
    assert metar.bracket_of("Will the highest temperature in Miami be between 88-89°F on October 14?") is None
    c = metar.certainties(br, obs)
    # 13 kills "12 or below"; 15 kills 13 and 14; "15" stays open (it may yet be exceeded) and "16 or higher" is not reached
    assert [(x["bracket"], x["ts"] == obs.ts[i], x["yes_wins"]) for x, i in zip(c, (0, 1, 1))] == [(0, True, False), (1, True, False), (2, True, False)]
    assert metar.certainties([("above", 15)], obs)[0]["yes_wins"] is True
    S = book.SCALE
    f = metar.sure_side_fill([(round(.04 * S), 200.0), (round(.005 * S), 9000.0)], [(round(.06 * S), 50.0)], yes_wins=False, fee_rate=0.0)
    # the dead bracket still has a 4c bid: No costs 96c for 200 shares; the half-cent bid would cost 99.5c and is left alone
    assert f["best"] == pytest.approx(0.96) and f["shares"] == pytest.approx(100 / 0.96) and f["available_usd"] == pytest.approx(192.0)


def test_rules_reading_truth_table():
    from polybt import rules
    assert rules.view(0.9, 0.1) == "yes_harder" and rules.view(0.1, 0.9) == "yes_easier"
    assert rules.view(0.9, 0.5) == "none" and rules.view(0.5, 0.5) == "none" and rules.view(0.9, 0.9) == "none"   # unsettled or contradictory: no view
    assert set(rules.QUESTIONS) == {"harder", "easier"}


def test_nominee_scores_and_signals():
    from polybt import nominee
    day = pd.Timestamp("2026-11-04", tz="UTC")
    posts = pd.DataFrame([{"post_id": 1, "t_post": day + pd.Timedelta(hours=3), "handle": "@x", "text": "Ossoff wins re-election; DeSantis looks on"},
                          {"post_id": 2, "t_post": day + pd.Timedelta(hours=9), "handle": "@y", "text": "Poll: Ossoff surges among Democrats for 2028"},
                          {"post_id": 3, "t_post": day + pd.Timedelta(days=2), "handle": "@y", "text": "Ossoff again leads a straw poll"}])
    pr = nominee.pairs(posts)
    assert sorted(zip(pr.post_id, pr.candidate)) == [(1, "Jon Ossoff"), (1, "Ron DeSantis"), (2, "Jon Ossoff"), (3, "Jon Ossoff")]
    assert nominee.sign(0.9, 0.8, 0.1) == 1 and nominee.sign(0.9, 0.1, 0.8) == -1
    assert nominee.sign(0.5, 0.9, 0.1) == 0 and nominee.sign(0.9, 0.8, 0.8) == 0 and nominee.sign(0.9, 0.5, 0.1) == 0   # not about them, or unsettled
    good, flat = {"about": 0.9, "helps": 0.9, "hurts": 0.1}, {"about": 0.9, "helps": 0.2, "hurts": 0.2}
    cache = {(1, "Jon Ossoff"): good, (2, "Jon Ossoff"): good, (3, "Jon Ossoff"): good, (1, "Ron DeSantis"): flat}
    d = nominee.daily_scores(pr, cache)
    assert d[(d.candidate == "Jon Ossoff") & (d.day == day)].net.item() == 2 and d[d.candidate == "Ron DeSantis"].net.item() == 0
    s = nominee.signals(d)
    # two agreeing posts on the 4th open a position at 00:00 on the 5th; one post on the 6th is not a signal
    assert len(s) == 1 and s.iloc[0].entry == pd.Timestamp("2026-11-05", tz="UTC") and s.iloc[0].direction == 1


def test_nominee_holding_rule_trades_only_on_a_change_of_target():
    from polybt import book, nominee
    S = book.SCALE
    mon = [pd.Timestamp("2026-07-06", tz="UTC") + pd.Timedelta(days=7 * i) for i in range(4)]
    daily = pd.DataFrame({"candidate": "X", "day": [mon[0] - pd.Timedelta(days=3), mon[0] - pd.Timedelta(days=2), mon[2] + pd.Timedelta(days=1)], "net": [-2, -1, 1]})
    tg = nominee.targets(daily, mon)
    assert tg.target.tolist() == [-1, -1, -1, 0]       # -3 within 28 days for three Mondays; the +1 brings it to -2: flat
    # Yes is 0.30 bid / 0.31 offered at the start and 0.20 / 0.21 when the position is closed
    books = {mon[0]: ([(round(.30 * S), 1e6)], [(round(.31 * S), 1e6)]), mon[3]: ([(round(.20 * S), 1e6)], [(round(.21 * S), 1e6)])}
    t = nominee.trade_targets(tg, lambda c, day: books.get(day), 0.0, pd.Timestamp("2026-08-03", tz="UTC"))
    assert len(t) == 1 and t.iloc[0].side == -1 and t.iloc[0].opened == mon[0] and t.iloc[0].closed == mon[3]
    # No bought at 1 - 0.30 = 0.70, sold at 1 - 0.21 = 0.79: one round trip, not one a week
    assert t.iloc[0].pnl == pytest.approx(100 / 0.70 * 0.79 - 100) and t.iloc[0].sold_all


def test_jump_detection():
    from polybt import jumps
    t = np.arange(0, 200 * 60, 60)
    p = pd.Series(0.30, index=t)
    p[p.index >= 50 * 60] = 0.45                       # 15c in one minute at minute 50
    p[p.index >= 120 * 60] = 0.52                      # 7c later: not a jump
    j, = jumps.find_jumps(p)
    assert j["t"] == 49 * 60 and j["t_done"] == 50 * 60 and j["p_before"] == 0.30 and j["p_after"] == 0.45
    slow = pd.Series(np.linspace(0.3, 0.6, 200), index=t)   # 30c over 200 minutes is a drift, not a jump
    assert jumps.find_jumps(slow) == []


def test_search_terms_and_paging_for_a_move():
    from polybt import jumps
    assert jumps.query_terms("Pete Hegseth out as Secretary of Defense by December 31?") == "Pete Hegseth"
    assert jumps.query_terms("Will the Republicans win the Nebraska Senate race in 2026?") == "Nebraska"
    assert jumps.query_terms("US x Iran ceasefire continues through October 31?", {"iran": 9, "ceasefire": 4}) == "Iran"
    calls = []
    def get(path, **kw):
        calls.append(kw["query"]); return {"tweets": [{"id": "7"}, {"id": str(len(calls))}]}
    got = jumps.search_before("Hegseth", 1_794_000_000, 1_794_000_800, get)
    # three slices of six minutes (the last one cut at the window's end); a post returned twice is kept once
    assert len(calls) == 3 and "since_time:1794000720 until_time:1794000800" in calls[2]
    assert [x["id"] for x in got] == ["7", "1", "2", "3"]


def test_post_direction_for_a_market():
    from polybt import jumps
    assert jumps.direction({"about": 0.9, "yes_up": 0.8, "yes_down": 0.1}) == 1
    assert jumps.direction({"about": 0.9, "yes_up": 0.1, "yes_down": 0.9}) == -1
    assert jumps.direction({"about": 0.4, "yes_up": 0.9, "yes_down": 0.1}) == 0       # not about this market
    assert jumps.direction({"about": 0.9, "yes_up": 0.8, "yes_down": 0.8}) == 0       # contradictory: no view


def test_unconditional_pipeline_candidates_signals_and_trade():
    from polybt import book, pipeline
    S = book.SCALE
    t = pd.Timestamp("2026-11-05 12:00", tz="UTC")
    m = pd.DataFrame({"market_id": ["a", "b", "c"], "question": ["Pete Hegseth out as Secretary of Defense by December 31?",
                                                               "Will Hegseth visit Kyiv before 2027?", "Will the Fed cut rates in December?"],
                      "created_at": [t - pd.Timedelta(days=30), t + pd.Timedelta(days=1), t - pd.Timedelta(days=30)], "closed_at": pd.NaT})
    c = pipeline.Candidates(m)
    assert c.for_post("BREAKING: Trump fires Defense Secretary Pete Hegseth", t) == [0]     # b is not listed yet, c shares nothing
    assert c.for_post("Hegseth speaks", t) == []                                               # one shared word is not enough
    j = pd.DataFrame([{"t_ms": 1000, "market_id": "a", "about": .9, "yes_up": .9, "yes_down": .1, "new_event": .9},
                      {"t_ms": 61000, "market_id": "a", "about": .9, "yes_up": .9, "yes_down": .1, "new_event": .9},   # within the hour: not new
                      {"t_ms": 2000, "market_id": "c", "about": .9, "yes_up": .9, "yes_down": .1, "new_event": .2}])   # opinion, not an event
    s = pipeline.signals(j)
    assert len(s) == 1 and s.iloc[0].t_ms == 1000 and s.iloc[0]["dir"] == 1
    # Yes 0.40 / 0.42 when the post appears and half a second later; 0.50 / 0.52 thirty minutes on
    t0 = 10**12
    st = {q: ([(round(.40 * S), 1e5)], [(round(.42 * S), 1e5)]) for q in pipeline.queries(t0)}
    st[t0 + 500_000 + 1800 * 10**6] = ([(round(.50 * S), 1e5)], [(round(.52 * S), 1e5)])
    tr = pipeline.trade(st, t0, +1, 0.0)[0]
    assert tr["latency_s"] == 0.5 and tr["px"] == pytest.approx(0.42) and tr["pnl_300s"] == pytest.approx(100 / .42 * .40 - 100)
    assert tr["pnl_1800s"] == pytest.approx(100 / .42 * .50 - 100)
    assert tr["est_cost"] == pytest.approx(0.02 / 0.42)                      # a 2c spread on a 42c offer, no fee
    assert pipeline.trade(st, t0, +1, 0.04)[0]["est_cost"] == pytest.approx(0.02 / 0.42 + 2 * 0.04 * 0.58)
    no = pipeline.trade(st, t0, -1, 0.0)[0]                   # the No side: bought at 1 - 0.40, sold at 1 - 0.52
    assert no["px"] == pytest.approx(0.60) and no["pnl_1800s"] == pytest.approx(100 / .60 * .48 - 100)
    st[t0 + 500_000] = ([(round(.40 * S), 1e5)], [(round(.47 * S), 1e5)])    # the offer ran away before the order landed
    assert pipeline.trade(st, t0, +1, 0.0)[0]["status"] == "wide book"


def test_date_ladder_parsing_and_order():
    from polybt import dateladder
    k, w, d = dateladder.deadline("Putin out as President of Russia by December 31, 2026?")
    assert (k, w, d) == ("Putin out as President of Russia by #?", "by", pd.Timestamp("2026-12-31"))
    assert dateladder.deadline("Netanyahu out by end of 2026?")[2] == pd.Timestamp("2026-12-31")
    assert dateladder.deadline("Iran leadership change by November 30?")[2] == pd.Timestamp("2026-11-30")
    assert dateladder.deadline("Iran leadership change by June 30, 2027?")[2] == pd.Timestamp("2027-06-30")
    assert dateladder.deadline("Will Crude Oil reach a new all-time high by March 31?")[2] == pd.Timestamp("2027-03-31")   # no year, before October
    assert dateladder.deadline("Will the Fed cut rates?") is None
    m = pd.DataFrame({"market_id": list("abcde"), "event_id": ["e"] * 3 + ["f"] * 2,
                      "question": ["Putin out by November 30?", "Putin out by December 31?", "Putin out by June 30, 2027?",
                                   "Ceasefire continues through November 15?", "Ceasefire continues through December 31?"]})
    g = dateladder.groups(m).set_index("market_id")
    assert g.loc[["c", "b", "a"], "rank"].tolist() == [0, 1, 2]        # by: the latest deadline is the easiest
    assert g.loc[["d", "e"], "rank"].tolist() == [0, 1]                # through: the earliest is the easiest


def test_injury_bet_and_next_game():
    from polybt import injuries
    good = {"about": 0.9, "new_event": 0.9, "hurts": 0.1, "helps": 0.9}
    assert injuries.bet(good) == 1 and injuries.bet({**good, "hurts": 0.9, "helps": 0.1}) == -1
    assert injuries.bet({**good, "new_event": 0.3}) == 0 and injuries.bet({**good, "about": 0.5}) == 0 and injuries.bet({**good, "hurts": 0.8}) == 0
    t = pd.Timestamp("2026-11-12 03:30", tz="UTC")                     # 10:30 pm on 11 November in New York
    u = pd.DataFrame({"market_id": ["old", "tonight", "next"], "fee_type": "sports_fees_v3", "question": ["Lakers vs. Suns", "Warriors vs. Lakers", "Lakers vs. Kings"],
                      "slug": ["nba-lal-phx-2026-11-09", "nba-gsw-lal-2026-11-11", "nba-lal-sac-2026-11-13"], "outcome_a": ["Lakers", "Warriors", "Lakers"],
                      "outcome_b": ["Suns", "Lakers", "Kings"], "created_at": t - pd.Timedelta(days=5), "closed_at": [t - pd.Timedelta(days=2), pd.NaT, pd.NaT]})
    g = injuries.games(u)
    row, first = injuries.next_game(g, "nba", "Lakers", t)
    assert row.market_id == "tonight" and first == -1                  # still 11 November in the US; the Lakers are the second outcome
    assert injuries.next_game(g, "nba", "Lakers", t + pd.Timedelta(days=1))[0].market_id == "next"
    assert injuries.next_game(g, "nba", "Celtics", t) is None










def test_venues_put_both_books_in_one_shape():
    from polybt import venues
    k = {"orderbook_fp": {"yes_dollars": [["0.30", "10"], ["0.35", "5"]], "no_dollars": [["0.55", "7"], ["0.60", "4"]]}}
    assert venues.kalshi_offers(k, True) == [(0.40, 4.0), (0.45, 7.0)]      # buy Yes = meet the No bids at 1 - price
    assert venues.kalshi_offers(k, False) == [(0.65, 5.0), (0.70, 10.0)]
    p = {"bids": [{"price": "0.30", "size": "10"}], "asks": [{"price": "0.42", "size": "3"}, {"price": "0.40", "size": "2"}]}
    assert venues.poly_offers(p, True) == [(0.40, 2.0), (0.42, 3.0)]
    assert venues.poly_offers(p, False) == [(0.70, 10.0)]
    t = venues.take([(0.40, 2.0), (0.90, 5.0)], 0.0, max_px=0.85)            # the 90c level is above the cap
    assert t["shares"] == 2.0 and abs(t["profit_if_right"] - 1.2) < 1e-9
    t = venues.take([(0.50, 100.0)], 0.0, usd=10)
    assert abs(t["cost"] - 10) < 1e-9 and abs(t["shares"] - 20) < 1e-9




def test_races_tie_a_post_to_one_contest():
    import pandas as pd
    from polybt import races
    assert races.parse("Will the Democratic Party win the NJ-02 House seat?") == {"party": "D", "office": "house", "place": "NJ-02"}
    assert races.parse("Will the Republicans win the Florida governor race in 2026?") == {"party": "R", "office": "governor", "place": "Florida"}
    assert races.parse("Will Dan Sullivan win the Alaska Senate race in 2026?") is None
    assert races.office_text("house", "NJ-02") == "U.S. House of Representatives, NJ-02 (New Jersey's 2nd congressional district)"
    assert [races.ordinal(n) for n in (1, 3, 11, 12, 22, 23)] == ["1st", "3rd", "11th", "12th", "22nd", "23rd"]
    race = {"office": "house", "place": "NJ-02", "markets": {"D": {"name": "Zack Mullock"}, "R": {"name": None}}}
    assert races.state_for(race)["republican"] == "the Republican nominee"
    assert races.query(race).startswith('("Zack Mullock" OR "NJ-02" OR "NJ-2") (wins OR win OR won ')
    # the winner's price: 86c, dips to 78c, climbs, settles at 95c+ from minute 5 on
    p = pd.Series([.86, .78, .85, .93, .96, .94, .97, .99], index=[0, 60, 120, 180, 240, 300, 360, 420])
    assert races.final_run(p) == (60, 360)                       # last minute at 80c or less; start of the final stay at 95c+
    assert races.final_run(pd.Series([.93, .96, .99], index=[0, 60, 120])) is None      # never at 90c or less: nothing to price
    assert races.final_run(pd.Series([.50, .60, .70], index=[0, 60, 120])) is None      # not settled by the end
    a = {"about": .9, "dem_won": .9, "rep_won": .1, "desk": .9}
    assert races.call(a) == 1 and races.call({**a, "dem_won": .1, "rep_won": .9}) == -1
    assert races.call({**a, "about": .4}) == 0 and races.call({**a, "rep_won": .5}) == 0   # another race; an unclear winner


def test_xlag_compares_a_kalshi_fill_with_polymarkets_earlier_bid():
    import importlib.util
    import pandas as pd
    from polybt import xlag
    # a Kalshi taker paid 40c while Polymarket bid 60c a second earlier: 20c less both taker fees is locked in
    x = pd.DataFrame({"p": [.40, .58, .40], "pm_bid": [.60, .60, float("nan")]})
    g = xlag.locked(x, pm_fee=0.05, margin=0.02)
    assert abs(g.iloc[0] - (.20 - .07 * .4 * .6 - .05 * .6 * .4)) < 1e-9
    assert pd.isna(g.iloc[1]) and pd.isna(g.iloc[2])               # 2c gap does not clear the fees; no Polymarket book
    spec = importlib.util.spec_from_file_location("xlag_jumps", "scripts/xlag_jumps.py")
    xj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xj)
    p = pd.Series([.30, .30, .31, .38, .39, .40, .41, .50], index=[0, 60, 120, 180, 240, 300, 360, 420])
    assert xj.candidates(p) == [60]                                # 7c in a minute at 180 s; the 9c move at 420 s is inside its 10 quiet minutes




def test_price_touch_reads_the_window_a_question_names():
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location("price_touch", "scripts/price_touch.py")
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    ts = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())                          # noqa: E731
    made = pd.Timestamp("2026-08-25 03:43", tz="UTC")
    assert pt.window("on November 5", made) == (ts("2026-11-05 05:00"), ts("2026-11-06 05:00"))       # a New York day, after the clocks went back
    assert pt.window("on October 5", made) == (ts("2026-10-05 04:00"), ts("2026-10-06 04:00"))        # ... and before
    assert pt.window("October 27-November 2", made) == (ts("2026-10-27 04:00"), ts("2026-11-03 05:00"))
    assert pt.window("in October", made) == (ts("2026-10-01 04:00"), ts("2026-11-01 04:00"))
    assert pt.window("by December 31, 2026", made) == (ts("2026-08-25 03:43"), ts("2027-01-01 05:00"))
    assert pt.window("before GTA VI", made) is None
    assert pt.Q.match("Will Bitcoin dip to $70,000 by December 31, 2026?").groups() == ("Bitcoin", "dip to", "70,000", "", "by December 31, 2026")








def test_noon_close_zscore_and_buying_no_from_the_yes_bids():
    import importlib.util
    import numpy as np
    import pandas as pd
    spec = importlib.util.spec_from_file_location("noon_close", "scripts/noon_close.py")
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    rng = np.random.default_rng(0)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-4, 700))), index=np.arange(1000, 1700))
    t = 1699
    z = nc.zscore(px, t, px.loc[t] * np.exp(-1e-3), 4)          # the strike 10 bp under the price, 4 s left, sigma about 1 bp
    assert 4 < z < 6 and nc.zscore(px, t, px.loc[t] * np.exp(1e-3), 4) < -4
    S = nc.S
    state = ([(int(.04 * S), 200.0), (int(.02 * S), 50.0)], [(int(.05 * S), 100.0)])
    sh, cost, best = nc.take(state, False, 0.07, .97)           # No costs 96c and 98c: only the first is within 97c
    assert sh == 200 and abs(best - .96) < 1e-9 and abs(cost - 200 * (.96 + .07 * .96 * .04)) < 1e-9
    assert nc.take(state, True, 0.07, .99)[0] == 100 and nc.take(None, True, 0.07, .99) == (0, 0, None)


def test_mention_fade_spends_the_budget_inside_the_band_cheapest_first():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mention_fade", "scripts/mention_fade.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    each = lambda q: q + mf.FEE * q * (1 - q)                                           # noqa: E731
    sh, cost = mf.buy([(.60, 100.0), (.50, 100.0), (.10, 1000.0), (.90, 1000.0)], usd=80.0)   # 10c and 90c are outside the band
    assert abs(cost - 80.0) < 1e-9 and abs(sh - (100 + (80 - 100 * each(.50)) / each(.60))) < 1e-9
    assert mf.buy([(.50, 10.0)], usd=80.0) == (10.0, 10 * each(.50)) and mf.buy([]) == (0.0, 0.0)


def test_mention_flow_taker_and_maker_are_mirror_images_before_the_fee():
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location("mention_flow", "scripts/mention_flow.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    hour = 3_600_000_000
    t = pd.DataFrame({"ts": [1 * hour, 7 * hour, 30 * hour], "side": [1, -1, 1], "price": [.60, .30, .95], "shares": [100.0, 50.0, 10.0]})
    c = {(side, band, age): (shares, paid, profit, fee) for side, band, age, shares, paid, profit, fee in fl.cells(t, 0, yes=False)}
    assert abs(c[(1, 6, "under 6 h")][2] + 60) < 1e-9 and abs(c[(1, 6, "under 6 h")][1] - 60) < 1e-9     # bought Yes at 60c, not said: lost $60
    assert abs(c[(-1, 3, "6 to 24 h")][2] - 15) < 1e-9 and abs(c[(-1, 3, "6 to 24 h")][1] - 35) < 1e-9   # sold Yes at 30c = paid 70c for No: +$15
    assert (1, 9, "over 24 h") in c and fl.cells(t.iloc[:0], 0, True) == []


def test_mention_tickets_resting_offer_fills_only_behind_the_queue_or_on_a_trade_through():
    import numpy as np
    import pandas as pd
    from polybt import maker
    old, maker.QUOTE_USD = maker.QUOTE_USD, 20.0
    try:
        grid = np.arange(0, 10) * 10**6
        top = np.vstack([np.full(10, .10), np.full(10, 300.0), np.full(10, .08), np.full(10, 50.0)])       # offer 10c x 300, bid 8c
        size = 20.0 / .09
        buy = lambda ts, px, sh: pd.DataFrame({"ts": [ts], "side": [1], "price": [px], "shares": [sh]})    # noqa: E731
        short = maker.simulate(top, grid, buy(1_500_000, .10, 200.0), 0.0, 0.0, sides=(-1,))               # 200 of the 300 ahead of us trade
        assert short["fills"] == 0 and short["pos"] == 0
        behind = maker.simulate(top, grid, buy(1_500_000, .10, 350.0), 0.0, 0.0, sides=(-1,))              # 50 reach our order
        assert behind["fills"] == 1 and abs(behind["pos"] + 50) < 1e-9 and abs(behind["cash"] - 5.0) < 1e-9
        through = maker.simulate(top, grid, buy(1_500_000, .30, 10.0), 0.0, 0.0, sides=(-1,))              # the word is said: lifted in full at 10c
        assert abs(through["pos"] + size) < 1e-6
    finally:
        maker.QUOTE_USD = old


def test_kalshi_tickets_offer_a_cent_under_the_last_purchase_fills_on_later_purchases_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location("kalshi_tickets", "scripts/kalshi_tickets.py")
    kt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kt)
    # a purchase at 5c puts our offer at 4c from t=1; the purchase at t=0.5 is too early, the one at t=2 fills 30
    assert kt.sell([0, 0.5, 2], [.05, .05, .05], [10, 10, 30]) == {4: [30.0, 1]}
    # the word is said: a purchase at 60c lifts the whole resting order (100) at our 4c, and quoting stops
    assert kt.sell([0, 5, 6], [.05, .60, .60], [10, 500, 500]) == {4: [100.0, 1]}
    # the market moves under us (3c): no fill, re-priced to 2c, then filled there; nothing can be improved at 1c
    assert kt.sell([0, 5, 9], [.05, .03, .03], [10, 10, 40]) == {2: [40.0, 1]} and kt.sell([0, 5], [.01, .01], [10, 10]) == {}
    # never more than CAP contracts a market side
    many = kt.sell(list(range(0, 40, 2)), [.05] * 20, [1000] * 20)
    assert sum(v[0] for v in many.values()) == kt.CAP


def test_weather_peak_holder_finds_the_bracket_of_the_running_maximum():
    import importlib.util
    spec = importlib.util.spec_from_file_location("weather_peak", "scripts/weather_peak.py")
    wp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wp)
    br = [("below", 11), ("exact", 12), ("exact", 13), ("above", 14)]
    assert [wp.holder(br, t) for t in (9, 11, 12, 13, 14, 20)] == [0, 0, 1, 2, 3, 3]
    assert wp.holder([("exact", 12)], 15) is None


def test_taker_map_template_groups_a_family():
    import importlib.util
    spec = importlib.util.spec_from_file_location("taker_map", "scripts/taker_map.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    a = tm.template("Will the highest temperature in Warsaw be 14°C on November 3?")
    assert a == tm.template("Will the highest temperature in Warsaw be 9°C on October 21?") == "Will the highest temperature in Warsaw be #°C on MON #?"
    assert tm.template('Will Trump say "Tariff" during his rally?') == tm.template('Will Trump say "Border" during his rally?')


def test_favourites_side_picks_the_favourite_and_no_is_bought_from_the_yes_bids():
    import importlib.util
    spec = importlib.util.spec_from_file_location("favourites", "scripts/favourites.py")
    fv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fv)
    S = fv.S
    yes_fav = ([(int(.92 * S), 500.0)], [(int(.94 * S), 50.0), (int(.96 * S), 1000.0), (int(.98 * S), 1000.0)])
    yes, offers, bid = fv.side(yes_fav)
    assert yes and abs(offers[0][0] - .94) < 1e-9 and abs(bid - .92) < 1e-9
    sh, cost, fee = fv.buy(offers)                                   # 50 at 94c, the rest of $100 at 96c, nothing at 98c
    assert abs(cost - 100) < 1e-9 and abs(sh - (50 + (100 - 47) / .96)) < 1e-9 and fee > 0
    no_fav = ([(int(.06 * S), 300.0), (int(.05 * S), 300.0)], [(int(.08 * S), 100.0)])     # Yes 6c bid / 8c offered: No is 94c
    yes, offers, bid = fv.side(no_fav)
    assert not yes and abs(offers[0][0] - .94) < 1e-9 and abs(bid - .92) < 1e-9
    assert fv.side(([(int(.50 * S), 1.0)], [(int(.52 * S), 1.0)])) is None and fv.side(None) is None












def test_btc5m_maker_side_is_the_mirror_of_the_taker():
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("btc5m_makers", "scripts/btc5m_makers.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    side, price, size, won = np.array(["BUY", "BUY", "SELL"]), np.array([.60, .60, .30]), np.array([10., 10., 10.]), np.array([1., 0., 1.])
    pnl, put = bm.maker(side, price, size, won)
    assert np.allclose(pnl, [-4, 6, 7]) and np.allclose(put, [4, 4, 3])        # sold a winner at 60c, sold a loser at 60c, bought a winner at 30c


def test_btc5m_quote_waits_behind_the_queue_and_is_run_over_while_its_cancel_is_in_flight():
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("btc5m_quotes", "scripts/btc5m_quotes.py")
    bq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bq)
    bk = ({5000: 100.0}, {5100: 100.0})
    low = ({4800: 100.0}, {4900: 100.0})                                    # the market drops 2c at step 6
    books, move = [bk] * 6 + [low] * 6, np.zeros(12)
    sim = lambda tr, L: bq.simulate(books, *map(np.array, zip(*tr)), move, L, False, 0, 12)      # noqa: E731
    # the bid lands at step 1 behind 100 shares: a sale of 120 at its price leaves it 20; a sale of 60 does not reach it
    assert sim([(3, -1, 5000, 120.0)], 1) == [(3, 1, 5000, 20.0)]
    assert sim([(3, -1, 5000, 60.0)], 1) == []
    # at step 6 the book is lower; with a 3-step cancel the old bid is still live at step 8 and a sale at 48c runs through it
    assert sim([(8, -1, 4800, 10.0)], 3) == [(8, 1, 5000, 50.0)]
    assert sim([(8, -1, 4800, 10.0)], 1) == []                              # a 1-step cancel had it out by step 7; the new bid sits behind 100
    fills = [(0, 1, 5000, 50.0), (0, -1, 5100, 50.0)]
    s = bq.score(fills, np.array([.505] + [.52] * 700), 1.0, 0.05, 0.2)
    assert round(s["mo20"], 6) == 0.5 and round(s["pnl"], 6) == 0.5 and s["pos"] == 0      # bought at 50c and sold at 51c: half a dollar either way


def test_feed_delay_sntp_offset_and_round_trip():
    import importlib.util
    import struct
    spec = importlib.util.spec_from_file_location("feed_delay", "scripts/feed_delay.py")
    fd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fd)
    stamp = lambda t: struct.pack("!II", int(t) + 2208988800, int(round((t % 1) * 2**32)))     # noqa: E731
    # we send at 100.000 by our clock; the server, 0.250 s ahead of us, gets it 10 ms later and answers 2 ms after that; it reaches us 10 ms on
    packet = b"\0" * 32 + stamp(100.260) + stamp(100.262)
    off, rt = fd.sntp(packet, 100.000, 100.022)
    assert abs(off - (-0.250)) < 1e-6 and abs(rt - 0.020) < 1e-6
    assert fd.pct([5, 1, 3, 2, 4], .5) == 3 and fd.pct([1, 2], .99) == 2


def test_news_guard_reads_the_price_before_and_after_a_post():
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("news_guard", "scripts/news_guard.py")
    ng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ng)
    pt = np.arange(0, 7200, 60.0)                                   # a price every minute for two hours
    pv = np.where(pt < 3300, .40, np.where(pt < 3660, .44, .50))    # 40c, then 44c from minute 55, then 50c from minute 61
    a = ng.around(pt, pv, 3630.0)                                   # a post half a minute before the second step
    assert a["p0"] == .44 and round(a["pre"], 6) == .04 and round(a["move"], 6) == .06
    assert ng.around(pt, pv, 7190.0) is None                        # no price ten minutes later
    assert ng.around(pt[:10], pv[:10], 3630.0) is None              # the last displayed price is an hour old




def test_btc5m_close_counts_the_seconds_already_in_the_average():
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("btc5m_close", "scripts/btc5m_close.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    px = np.full(200, 100.0)
    px[150:] = 101.0                                                    # the price steps up 1 with 50 s of the last minute still to come
    # at the end every second is known: 10 seconds at 100 and 50 at 101 average 100.83, above an opening average of 100.5
    assert bc.zscore(px, 199, 0, 100.5, 1e-4) == float("inf") and bc.zscore(px, 199, 0, 100.9, 1e-4) == float("-inf")
    # with 30 s to go the expected average is the same 100.83, and what is left can move it by 101 * 1e-4 * 0.5 * sqrt(10)
    z = bc.zscore(px, 199, 30, 100.5, 1e-4)
    assert abs(z - (100 + 50 / 60 - 100.5) / (101 * 1e-4 * 0.5 * 10 ** .5)) < 1e-9










