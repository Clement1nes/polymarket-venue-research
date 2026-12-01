"""Confirm a calibration finding on real books.

The calibration screen uses the displayed price, which for a thin market hours before a game can be an old trade or
the middle of a wide book. A noisy price sorted into bands looks mispriced by construction: the extreme bands are
extreme partly by error. So a band only counts once it has been BOUGHT: the asks that were resting at 00:00 UTC of
game day, the taker fee, and $1 a share if the token won. Bands here are by the ask, which is what a buyer faces.
"""
import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from . import book, calib, config, bookarchive

USD = 100.0


def opening_book(token: str, day: pd.Timestamp):
    """The first full-book message in the token's L2 file for that day: (bids high->low, asks low->high, seconds
    after midnight it was stamped). Only the head of the file is downloaded. None if there is no file or no book."""
    r = requests.get(f"{bookarchive.BASE}/incremental_book_L2/{day:%Y/%m/%d}/{token}.csv.gz", timeout=120,
                     headers={"Authorization": f"Bearer {os.environ['BOOK_ARCHIVE_KEY']}", "Range": "bytes=0-150000"})
    if r.status_code not in (200, 206):
        return None
    lines = zlib.decompressobj(31).decompress(r.content).decode("utf-8", "replace").splitlines()[1:]
    return parse_first_message(lines[:-1], day)   # the last line of a partial download may be cut short


def parse_first_message(lines: list[str], day: pd.Timestamp):
    bids, asks, first = {}, {}, None
    for line in lines:
        f = line.split(",")
        if len(f) != 8 or f[4] != "true" or (first is not None and f[3] != first[1]):
            break                                 # the first message has ended
        first = first or (int(f[2]), f[3])
        (bids if f[5] == "bid" else asks)[round(float(f[6]) * book.SCALE)] = float(f[7])
    if first is None:
        return None
    return sorted(bids.items(), reverse=True), sorted(asks.items()), first[0] / 1e6 - day.timestamp()


def buy_all(d: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """Buy USD of each token of `n` randomly drawn settled markets at the asks resting at the start of game day (no
    more than MAX_SLIP above the best ask), pay the fee, settle at $1 or $0. One row per token."""
    d = d.dropna(subset=["final"])
    d = d[((d.final >= .97) | (d.final <= .03)) & (d.game_day >= pd.Timestamp("2026-05-26", tz="UTC"))]   # the archive starts 25 May
    d = d.sample(min(n, len(d)), random_state=seed)

    def one(r):
        out = []
        for token, won, shown in ((r.token_a, r.final >= .97, r.p0), (r.token_b, r.final <= .03, 1 - r.p0)):
            ob = opening_book(token, r.game_day)
            if not ob or not ob[1]:
                out.append({"market_id": r.market_id, "status": "no book or no offer"})
                continue
            bids, asks, age = ob
            best = asks[0][0]
            shares, cost, w = book.fak_buy(asks, USD, best + round(config.MAX_SLIP * book.SCALE))
            fee = book.fee(r.fee_rate, w)
            out.append({"market_id": r.market_id, "event_id": r.event_id, "kind": r.kind, "league": r.league, "status": "ok",
                        "book_age_s": age, "ask": best / book.SCALE, "bid": bids[0][0] / book.SCALE if bids else np.nan,
                        "displayed": shown, "shares": shares, "cost": cost, "fee": fee, "won": float(won),
                        "pnl": shares * won - cost - fee, "game_day": r.game_day})
        return out

    # Each market's result is written as soon as it is known, so a run that is stopped (this machine has been short
    # of memory) picks up where it left off instead of buying the same books again.
    import json
    cache_path = config.DATA / "confirm_cache.jsonl"
    # read line by line and keep only this draw's markets: the file holds every market ever bought (60 MB+), and
    # loading all of it cost 400 MB on a machine that had 700 MB free
    wanted, done = set(d.market_id), {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                 # a line torn by a stopped run: that market is simply bought again
                if isinstance(rec, dict) and "rows" in rec and rec.get("market_id") in wanted:
                    done[rec["market_id"]] = rec["rows"]
    todo = [r for r in d.itertuples() if r.market_id not in done]

    def safe(r):
        try:
            return r.market_id, one(r)
        except requests.RequestException:
            return r.market_id, None     # not cached: asked again next run, and a failed download is not "no book"

    with config.open_jsonl(cache_path) as out, ThreadPoolExecutor(4) as pool:
        for market_id, rows in pool.map(safe, todo):
            if rows is not None:
                out.write(json.dumps({"market_id": market_id, "rows": rows}, default=str) + "\n")
                out.flush()
                done[market_id] = rows
    res = pd.DataFrame([row for m in d.market_id if m in done for row in done[m]])
    if "game_day" in res.columns:
        res["game_day"] = pd.to_datetime(res.game_day, utc=True)
    return res


def table(g0: pd.DataFrame, by: list[str], seed: int = 7) -> pd.DataFrame:
    """Per group: what was paid, how often it won, and the return on money spent with an interval that resamples
    whole events (the markets of one game stand or fall together)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in g0.groupby(by):
        ev = g.groupby("event_id").agg(p=("pnl", "sum"), c=("cost", "sum"))
        pick = rng.integers(0, len(ev), (2000, len(ev)))
        boot = ev.p.to_numpy()[pick].sum(1) / ev.c.to_numpy()[pick].sum(1)
        rows.append({**dict(zip(by, k if isinstance(k, tuple) else (k,))), "tokens": len(g), "events": len(ev),
                     "avg_ask": g.ask.mean(), "paid_incl_fee": ((g.cost + g.fee) / g.shares).mean(), "win_rate": g.won.mean(),
                     "usd_filled": g.cost.sum() / (USD * len(g)), "pnl": g.pnl.sum(), "return": g.pnl.sum() / g.cost.sum(),
                     "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def report(c: pd.DataFrame, name: str) -> str:
    ok = c[c.status == "ok"].copy()
    ok["spread"] = ok.ask - ok.bid
    ok["band"] = pd.cut(ok.ask, calib.BANDS).astype(str)
    tight = ok[(ok.spread <= config.MAX_SPREAD) & ok.bid.notna()]
    fmt = lambda x: "```\n" + x.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    out = [f"# Buying at the real asks at the start of game day: {name}\n",
           f"{len(c):,} tokens of {c.market_id.nunique():,} settled markets; {int((c.status != 'ok').sum()):,} had no book or no "
           f"offer at 00:00 UTC. ${USD:,.0f} a token at the resting asks (up to {config.MAX_SLIP:.2f} above the best), fee paid, "
           "held to settlement. `return` = profit over money spent.\n",
           f"Median age of the book used: {ok.book_age_s.median():.1f} s after midnight. Median spread {ok.spread.median():.3f}. "
           f"The displayed price was within 2c of the ask for {((ok.ask - ok.displayed).abs() <= .02).mean():.0%} of tokens "
           f"and more than 5c below it for {((ok.ask - ok.displayed) > .05).mean():.0%}.\n",
           "## Every token with an offer, by the ask\n", fmt(table(ok, ["band"])),
           f"## Books no wider than {config.MAX_SPREAD:.2f} with a bid, by kind of market and ask\n", fmt(table(tight, ["kind", "band"])),
           "## Tight books, all bands together, by kind\n", fmt(table(tight, ["kind"])),
           "## Wide or one-sided books, by kind\n", fmt(table(ok[~ok.index.isin(tight.index)], ["kind"]))]
    if "volume" in ok.columns:
        tight = tight.assign(lifetime_volume=np.where(tight.volume >= config.UNIVERSE_MIN_VOLUME, "b $10k and over", "a under $10k"),
                             side=np.where(tight.ask <= .35, "a ask up to 35c", np.where(tight.ask >= .65, "c ask 65c and over", "b between")))
        out += ["## Tight books: the same trade split by what the market went on to trade in its lifetime\n",
                "Lifetime volume is only known afterwards. If the profit lives only in the high-volume rows, it comes from "
                "choosing markets by hindsight, not from the prices.\n",
                fmt(table(tight[tight.kind.isin(["total", "spread"])], ["lifetime_volume", "side"])),
                "## Tight books, spread and total markets, every market regardless of volume\n",
                fmt(table(tight[tight.kind.isin(["total", "spread"])], ["side"]))]
    ok.to_parquet(config.DATA / f"confirm_{name}.parquet")
    path = config.ROOT / "reports" / f"confirm_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)


def all_settled_sports_markets(start: str, end: str) -> pd.DataFrame:
    """EVERY settled sports market whose scheduled end falls in [start, end), with no volume floor, and how it
    settled according to Polymarket itself (`outcomePrices`).

    Why this exists: the main universe keeps markets with $10k+ of lifetime volume. For the win-the-game market that
    is harmless, but an alternate line ("over 5.5 goals", "favourite by 10.5") only trades that much when the game
    goes its way. Selecting on lifetime volume therefore selects the alternate lines whose long shot came in, and a
    hold-to-settlement test on them shows a profit that was never available in advance.
    """
    import json
    import time
    path = config.DATA / f"sports_all_{start}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    # asked for by market type: without it the listing is mostly five-minute crypto markets, hundreds of thousands a day
    spans, rows = [(pd.Timestamp(start), pd.Timestamp(end), kind) for kind in ("totals", "spreads")], {}
    while spans:
        lo, hi, kind = spans.pop()
        offset = 0
        while True:
            if offset >= 2000:                      # Gamma refuses deeper offsets: halve the span
                if hi - lo > pd.Timedelta(minutes=5):
                    mid = lo + (hi - lo) / 2
                    spans += [(lo, mid, kind), (mid, hi, kind)]
                # a five-minute span that still overflows (one kick-off slot) keeps its first 2,000: splitting an
                # instant would never end, and which 2,000 come back does not depend on how the games went
                break
            for attempt in range(5):
                try:
                    r = requests.get("https://gamma-api.polymarket.com/markets", timeout=60, params={
                        "closed": "true", "limit": 100, "offset": offset, "end_date_min": iso(lo), "end_date_max": iso(hi),
                        "sports_market_types": kind})
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            page = r.json()
            for m in page:
                tokens, prices = json.loads(m.get("clobTokenIds") or "[]"), json.loads(m.get("outcomePrices") or "[]")
                if not str(m.get("feeType") or "").startswith("sports") or len(tokens) != 2 or len(prices) != 2:
                    continue
                fee = m.get("feeSchedule") or {}
                rows[m["id"]] = {"market_id": m["id"], "event_id": str((m.get("events") or [{}])[0].get("id")),
                                 "question": m["question"], "slug": m.get("slug"), "token_a": tokens[0], "token_b": tokens[1],
                                 "fee_type": m["feeType"], "fee_rate": float(fee.get("rate", 0)) if m.get("feesEnabled") else 0.0,
                                 "created_at": m.get("startDate") or m.get("createdAt"), "final": float(prices[0]),
                                 "volume": float(m.get("volumeNum") or 0)}
            if len(page) < 100:
                break
            offset += 100
    d = pd.DataFrame(rows.values())
    d["created_at"] = pd.to_datetime(d.created_at, utc=True, format="ISO8601")
    d["game_day"] = pd.to_datetime(d.slug.fillna("").str.extract(r"(20\d{2}-[01]\d-[0-3]\d)")[0], utc=True, errors="coerce")
    d = d.dropna(subset=["game_day"])
    d = d[d.created_at < d.game_day]                 # listed before the day began, so it could be bought at 00:00
    q = d.question
    d["kind"] = np.where(q.str.startswith("Spread"), "spread", np.where(q.str.contains("O/U"), "total",
                         np.where(q.str.contains(r" vs\.? | win on ", regex=True), "winner", "other")))
    d["league"], d["p0"] = d.slug.str.split("-").str[0], np.nan
    d.to_parquet(path)
    return d


def settled_other_markets(universe: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Non-sports, non-crypto markets of the universe that closed in [start, end), with Polymarket's settlement, shaped
    for `buy_all` (the book used is the one at 00:00 UTC of the closing day). The universe keeps $10k+ of lifetime
    volume; a late upset draws volume, so if that floor biases anything it is AGAINST the favourite bought here."""
    import json
    path = config.DATA / f"other_settled_{start}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    u = universe[universe.closed_at.notna() & ~universe.fee_type.fillna("").str.startswith(("sports", "crypto"))]
    u = u[(u.closed_at >= pd.Timestamp(start, tz="UTC")) & (u.closed_at < pd.Timestamp(end, tz="UTC"))].copy()
    final = {}
    ids = u.market_id.astype(str).tolist()
    for i in range(0, len(ids), 50):
        r = requests.get("https://gamma-api.polymarket.com/markets", timeout=60,
                         params=[("closed", "true"), ("limit", 100)] + [("id", x) for x in ids[i:i + 50]])
        r.raise_for_status()
        for m in r.json():
            prices = json.loads(m.get("outcomePrices") or "[]")
            if len(prices) == 2:
                final[str(m["id"])] = float(prices[0])
    u["final"] = u.market_id.astype(str).map(final)
    u["game_day"] = u.closed_at.dt.normalize()
    u = u[u.created_at < u.game_day]                 # listed before the day began
    u["kind"], u["league"], u["p0"] = u.fee_type, u.fee_type, np.nan
    u.to_parquet(path)
    return u


OTHER_TAGS = {"politics": 2, "weather": 84, "culture": 596, "economy": 100328, "tech": 1401, "world": 101970}


def all_settled_tagged(start: str, end: str) -> pd.DataFrame:
    """EVERY closed market under the non-sports, non-crypto category tags whose end date falls in [start, end): no
    volume floor (see all_settled_sports_markets for why that matters), settlement from Polymarket itself. Shaped
    for `buy_all`; the book used is the one at 00:00 UTC of the day the market actually closed."""
    import json
    import time
    path = config.DATA / f"other_all_{start}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    spans, rows = [(pd.Timestamp(start), pd.Timestamp(end), tag) for tag in OTHER_TAGS.values()], {}
    while spans:
        lo, hi, tag = spans.pop()
        offset = 0
        while True:
            if offset >= 2000:                      # Gamma refuses deeper offsets: halve the span (as for sports)
                if hi - lo > pd.Timedelta(minutes=5):
                    mid = lo + (hi - lo) / 2
                    spans += [(lo, mid, tag), (mid, hi, tag)]
                break
            for attempt in range(5):
                try:
                    r = requests.get("https://gamma-api.polymarket.com/markets", timeout=60, params={
                        "closed": "true", "limit": 100, "offset": offset, "end_date_min": iso(lo), "end_date_max": iso(hi), "tag_id": tag})
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            page = r.json()
            for m in page:
                tokens, prices = json.loads(m.get("clobTokenIds") or "[]"), json.loads(m.get("outcomePrices") or "[]")
                ftype = str(m.get("feeType") or "none")
                if ftype.startswith(("sports", "crypto")) or len(tokens) != 2 or len(prices) != 2 or not m.get("closedTime"):
                    continue
                fee = m.get("feeSchedule") or {}
                rows[m["id"]] = {"market_id": m["id"], "event_id": str((m.get("events") or [{}])[0].get("id")), "question": m["question"],
                                 "token_a": tokens[0], "token_b": tokens[1], "kind": ftype, "league": ftype,
                                 "fee_rate": float(fee.get("rate", 0)) if m.get("feesEnabled") else 0.0,
                                 "created_at": m.get("startDate") or m.get("createdAt"), "closed_at": m["closedTime"],
                                 "end_date": m.get("endDate"), "final": float(prices[0]), "volume": float(m.get("volumeNum") or 0)}
            if len(page) < 100:
                break
            offset += 100
    d = pd.DataFrame(rows.values())
    d["created_at"] = pd.to_datetime(d.created_at, utc=True, format="ISO8601")
    d["closed_at"] = pd.to_datetime(d.closed_at.str.replace(" ", "T").str.replace(r"\+00$", "+00:00", regex=True), utc=True, format="ISO8601")
    # end_day is the scheduled end, known in advance; game_day (the day it actually closed) is not, for markets that
    # can close early. A test that must be free of hindsight sets game_day = end_day before buying.
    d["end_day"] = pd.to_datetime(d.end_date, utc=True, format="ISO8601", errors="coerce").dt.normalize()
    d["game_day"], d["p0"] = d.closed_at.dt.normalize(), np.nan
    d = d[d.created_at < d.game_day]
    d.to_parquet(path)
    return d
