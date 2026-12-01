"""Do wallets whose purchases won in one period keep winning in the next, and can they be followed?

Polymarket's public data API (data-api.polymarket.com/v2/trades, no key) gives every fill with the wallet that made
it. Earlier tests followed large trades without knowing whose they were. Here:

  RANKING PERIOD   every taker BUY in markets that settled in it, valued at settlement: shares * (payout - price).
                   A wallet is eligible with >= MIN_EVENTS events, >= MIN_BUYS buys and >= MIN_COST spent. Its score
                   is profit / sqrt(sum of squared per-event profits): a t-like statistic in which one lucky event
                   cannot carry a wallet. Top N by score = "proven"; bottom N and a random N of the eligible are the
                   controls.
  FOLLOW PERIOD    markets that settled later, trades stamped after the ranking period ended (nothing used to rank
                   a wallet is later than the first trade followed).
                   1. persistence: the same wallets' own later buys, at their own prices;
                   2. following: each later buy copied `latency` seconds after its block time at the offers then
                      recorded (the archive), taker fee paid, held to settlement.
Fixed before any follow-period number was seen (2026-11-17). Sells are not followed; maker fills are not counted
(the API serves each fill once, on the taker's side).
"""
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

from . import book, config, bookarchive

API = "https://data-api.polymarket.com/v2/trades"
MIN_EVENTS, MIN_BUYS, MIN_COST, TOP_N = 10, 30, 1000.0, 100
FOLLOW_LATENCIES_S = (10, 60, 300)
FOLLOW_USD = 100.0
COOLDOWN_S = 3600            # one follow per wallet and token an hour


def event_trades(event_ids: list[str]):
    """Every taker fill of up to 20 events, newest first, page by page."""
    cursor = None
    while True:
        params = {"event_id": ",".join(event_ids), "limit": 1000, **({"cursor": cursor} if cursor else {})}
        for attempt in range(8):
            try:
                r = requests.get(API, params=params, timeout=90)
            except requests.RequestException:
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200:
                break
            time.sleep(float(r.headers.get("Retry-After", 3 * (attempt + 1))))
        else:
            raise RuntimeError(f"data API kept failing for events {event_ids[:3]}...")
        page = r.json()
        yield from page["data"]
        cursor = page["pagination"].get("next_cursor")
        if not cursor:
            return


def payouts(markets: pd.DataFrame) -> dict:
    """token id -> (payout 1.0/0.0, event id, market id) for markets that settled cleanly at 0 or 1."""
    out = {}
    for m in markets.itertuples():
        if m.final >= .97 or m.final <= .03:
            out[m.token_a] = (float(m.final >= .97), m.event_id, m.market_id)
            out[m.token_b] = (float(m.final <= .03), m.event_id, m.market_id)
    return out


def fold(per_event: dict, totals: dict) -> None:
    """per_event: (wallet, event) -> [cost, pnl, buys]. Adds each finished event to the wallet's running totals
    [cost, pnl, buys, events, sum of squared event pnl]."""
    for (wallet, _), (cost, pnl, n) in per_event.items():
        t = totals[wallet]
        t[0] += cost; t[1] += pnl; t[2] += n; t[3] += 1; t[4] += pnl * pnl


def aggregate(markets: pd.DataFrame, name: str, since: int = 0, keep: set | None = None) -> pd.DataFrame:
    """Per-wallet totals of taker buys over the events of `markets`, trades stamped >= `since`. Buys by wallets in
    `keep` are also written out raw (data/wallet_buys_<name>.jsonl). Resumable: a checkpoint after every batch."""
    pay = payouts(markets)
    events = sorted(markets.event_id.unique())
    batches = [events[i:i + 20] for i in range(0, len(events), 20)]
    ck_path = config.DATA / f"wallets_{name}.json"
    ck = json.loads(ck_path.read_text(encoding="utf-8")) if ck_path.exists() else {"done": 0, "totals": {}, "trades": 0}
    totals = defaultdict(lambda: [0.0, 0.0, 0, 0, 0.0], ck["totals"])
    with config.open_jsonl(config.DATA / f"wallet_buys_{name}.jsonl") as raw:
        for b in range(ck["done"], len(batches)):
            per_event, kept = defaultdict(lambda: [0.0, 0.0, 0]), []
            for t in event_trades(batches[b]):
                if t["timestamp"] < since:
                    break                           # pages come newest first: everything after this is older still
                p = pay.get(t["token_id"])
                if p is None or t["side"] != "BUY":
                    continue
                cost = t["size"] * t["price"]
                e = per_event[(t["proxy_wallet"], p[1])]
                e[0] += cost; e[1] += t["size"] * p[0] - cost; e[2] += 1
                ck["trades"] += 1
                if keep and t["proxy_wallet"] in keep:
                    kept.append({"wallet": t["proxy_wallet"], "token": t["token_id"], "ts": t["timestamp"], "price": t["price"],
                                 "size": t["size"], "won": p[0], "event_id": p[1], "market_id": p[2]})
            fold(per_event, totals)
            for k in kept:
                raw.write(json.dumps(k) + "\n")
            raw.flush()
            ck.update(done=b + 1, totals=totals)
            tmp = ck_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ck), encoding="utf-8")
            tmp.replace(ck_path)                    # a stopped run never leaves half a checkpoint
    d = pd.DataFrame.from_dict(totals, orient="index", columns=["cost", "pnl", "buys", "events", "ss"]).rename_axis("wallet").reset_index()
    d["roi"], d["score"] = d.pnl / d.cost.where(d.cost > 0), d.pnl / np.sqrt(d.ss.where(d.ss > 0))
    return d


def groups(rank: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """The eligible wallets of the ranking period, labelled proven / worst / random / other."""
    e = rank[(rank.events >= MIN_EVENTS) & (rank.buys >= MIN_BUYS) & (rank.cost >= MIN_COST)].sort_values("score", ascending=False).copy()
    e["group"] = "other"
    e.iloc[:TOP_N, e.columns.get_loc("group")] = "proven"
    e.iloc[-TOP_N:, e.columns.get_loc("group")] = "worst"
    mid = e[e.group == "other"]
    e.loc[mid.sample(min(TOP_N, len(mid)), random_state=seed).index, "group"] = "random"
    return e


def follow(buys: pd.DataFrame, fee_rates: dict) -> pd.DataFrame:
    """Copy each buy (first per wallet and token an hour) `latency` seconds later at the recorded offers: at most
    FOLLOW_USD, never more than MAX_SLIP above the price the wallet paid, book no wider than MAX_SPREAD with a bid."""
    buys = buys.sort_values("ts")
    last, picks = {}, []
    for r in buys.itertuples():
        if r.ts - last.get((r.wallet, r.token), -10**12) >= COOLDOWN_S:
            last[(r.wallet, r.token)] = r.ts
            picks.append(r)
    out = []
    by_token_day = defaultdict(list)
    for r in picks:
        by_token_day[(r.token, pd.Timestamp(r.ts, unit="s").strftime("%Y-%m-%d"))].append(r)
    for (token, day), rs in by_token_day.items():
        qs = sorted({(r.ts + L) * 10**6 for r in rs for L in FOLLOW_LATENCIES_S})
        paths = bookarchive.l2_paths(token, qs[0], qs[-1])
        l2 = book.load_l2(paths) if paths else None
        states = dict(zip(qs, book.book_states(l2, qs))) if l2 else {}
        for r in rs:
            for L in FOLLOW_LATENCIES_S:
                st = states.get((r.ts + L) * 10**6)
                rec = {"wallet": r.wallet, "group": r.group, "token": token, "ts": r.ts, "event_id": r.event_id, "their_price": r.price,
                       "latency_s": L, "status": "no book", "spent": 0.0, "pnl": 0.0}
                if st and st[0] and st[1]:
                    bids, asks = st
                    if (asks[0][0] - bids[0][0]) / book.SCALE > config.MAX_SPREAD:
                        rec["status"] = "wide book"
                    else:
                        limit = round((r.price + config.MAX_SLIP) * book.SCALE)
                        shares, cost, w = book.fak_buy(asks, FOLLOW_USD, limit)
                        if shares <= 0:
                            rec["status"] = "price gone"
                        else:
                            fee = book.fee(fee_rates.get(r.market_id, config.FEE_RATE_FALLBACK), w)
                            rec.update(status="ok", px=cost / shares, shares=shares, spent=cost + fee, pnl=shares * r.won - cost - fee)
                        # the fade: buy the OTHER outcome at the same moment. Selling this token to its bids at p is
                        # buying the other one at 1-p (one book); never more than MAX_SLIP above 1 - the wallet's price
                        other = [(book.SCALE - p, s) for p, s in bids]
                        shares, cost, w = book.fak_buy(other, FOLLOW_USD, round((1 - r.price + config.MAX_SLIP) * book.SCALE))
                        if shares > 0:
                            fee = book.fee(fee_rates.get(r.market_id, config.FEE_RATE_FALLBACK), w)
                            rec.update(fade_px=cost / shares, fade_spent=cost + fee, fade_pnl=shares * (1 - r.won) - cost - fee)
                out.append(rec)
    return pd.DataFrame(out)
