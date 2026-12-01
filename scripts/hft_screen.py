"""Which Polymarket markets suit fast trading? python scripts/hft_screen.py markets|tape|report      (free, public APIs)

markets   every market that traded in the last 24 hours (open, or closed inside them), busiest first, with what a
          fast trader needs to know of each: turnover, quoted spread, taker fee and maker rebate, the hold the
          venue puts on a taker's order, how long the market lives.          -> data/hft_markets.jsonl
tape      the last fills of the busiest markets of each kind: fills a minute, their size, and how much of the
          taking is done by the five busiest wallets.                         -> data/hft_tape.jsonl
report    both, by kind of market.
sources   the same markets by the site each one settles on.
"""
import json
import re
import sys
import time

import pandas as pd
import requests

from polybt import config, wallets

GAMMA, OUT, TAPE = "https://gamma-api.polymarket.com/markets", config.DATA / "hft_markets.jsonl", config.DATA / "hft_tape.jsonl"
PER_KIND, FILLS = 6, 3000


def kind(m: dict) -> str:
    """A coarse family: what the market is about and how long it lives."""
    q, slug, fee = m.get("question") or "", m.get("slug") or "", m.get("feeType") or "no fee"
    if "Up or Down" in q:
        span = re.search(r"updown-(\d+[mh])", slug)
        return f"crypto up/down {span.group(1) if span else 'hourly+'}"
    if fee.startswith("sports") or m.get("sportsMarketType"):
        return f"sports {m.get('sportsMarketType') or 'other'}"
    return re.sub(r"_fees.*", "", fee)


def source(m: dict) -> str:
    """The site a market says it settles on: its resolution source, else the first link in its rules."""
    link = re.search(r"https?://[^\s)\"']+", f"{m.get('resolutionSource') or ''} {m.get('description') or ''}")
    return re.sub(r"^https?://(www\.)?|/.*$", "", link.group(0)) if link else "(none named)"


def pull(params: dict) -> list:
    rows, offset = [], 0
    while offset <= 2000:                                   # Gamma refuses offsets much past 2000
        for attempt in range(5):
            try:
                r = requests.get(GAMMA, timeout=60, params={**params, "limit": 100, "offset": offset, "order": "volume24hr", "ascending": "false"})
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
        else:
            break
        page = r.json()
        rows += page
        if len(page) < 100:
            break
        offset += 100
    return rows


def markets():
    now = pd.Timestamp.now(tz="UTC")
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")        # noqa: E731
    raw = pull({"active": "true", "closed": "false"})
    for h in range(0, 24, 3):                               # closed markets in three-hour spans: the short-lived ones are many
        raw += pull({"closed": "true", "end_date_min": iso(now - pd.Timedelta(hours=h + 3)), "end_date_max": iso(now - pd.Timedelta(hours=h))})
    seen = set()
    with open(OUT, "w", encoding="utf-8") as out:
        for m in raw:
            if m["id"] in seen or not float(m.get("volume24hr") or 0):
                continue
            seen.add(m["id"])
            fs = m.get("feeSchedule") or {}
            life = (pd.Timestamp(m["endDate"]) - pd.Timestamp(m["startDate"])).total_seconds() / 3600 if m.get("endDate") and m.get("startDate") else None
            out.write(json.dumps({"id": m["id"], "event": (m.get("events") or [{}])[0].get("id"), "question": m.get("question"), "slug": m.get("slug"), "kind": kind(m), "source": source(m), "closed": bool(m.get("closed")),
                                  "vol24": float(m["volume24hr"]), "liquidity": float(m.get("liquidityNum") or m.get("liquidity") or 0), "spread": m.get("spread"), "bid": m.get("bestBid"), "ask": m.get("bestAsk"),
                                  "tick": m.get("orderPriceMinTickSize"), "hold_s": m.get("secondsDelay") or 0, "fee": fs.get("rate") or 0, "rebate": fs.get("rebateRate") or 0, "reward": bool(m.get("rewardsMinSize")) and bool(m.get("rewardsMaxSpread")),
                                  "life_h": life, "condition": m.get("conditionId"), "at": int(now.timestamp())}) + "\n")
    print("markets with volume in the last 24 h:", len(seen))


def tape():
    M = pd.DataFrame(config.read_jsonl(OUT))
    top = M.groupby("kind").vol24.sum().nlargest(14).index
    done = {r["id"] for r in config.read_jsonl(TAPE)}
    with config.open_jsonl(TAPE) as out:
        for k in top:
            for m in M[(M.kind == k) & M.event.notna()].nlargest(PER_KIND, "vol24").itertuples():
                if m.id in done:
                    continue
                rows = []
                for t in wallets.event_trades([str(m.event)]):
                    if t.get("conditionId", t.get("condition_id")) in (None, m.condition):
                        rows.append(t)
                    if len(rows) >= FILLS:
                        break
                out.write(json.dumps({"id": m.id, "kind": k, "question": m.question, "fills": rows}) + "\n")
                out.flush()
                print(k, "|", m.question[:60], "|", len(rows), "fills", "| keys", sorted(rows[0])[:14] if rows else "", flush=True)


def pace(fills: list) -> dict:
    """What the takers of one market look like, from fills at 3-97c (the rest is dust after the result is known)."""
    f = pd.DataFrame([{"t": x["timestamp"], "usd": x["size"] * x["price"], "w": x["proxy_wallet"]} for x in fills if .03 <= x["price"] <= .97])
    if len(f) < 50:
        return {}
    by = f.groupby("w").usd.sum()
    return {"fills": len(f), "a_minute": len(f) / max((f.t.max() - f.t.min()) / 60, 1), "median_usd": f.usd.median(), "usd_from_1k_fills": f.usd[f.usd >= 1000].sum() / f.usd.sum(),
            "takers": len(by), "top5_share": by.nlargest(5).sum() / by.sum()}


def report():
    pd.set_option("display.width", 250)
    M = pd.DataFrame(config.read_jsonl(OUT))
    o = M[~M.closed]
    g = M.groupby("kind").agg(markets=("id", "size"), usd_24h=("vol24", "sum"), usd_per_market=("vol24", "median"), taker_fee=("fee", "median"), maker_rebate=("rebate", "median"), hold_s=("hold_s", "median"))
    g = g.join(o.groupby("kind").agg(open_now=("id", "size"), spread=("spread", "median"), liquidity=("liquidity", "median")))
    T = pd.DataFrame([{"kind": r["kind"], **pace(r["fills"])} for r in config.read_jsonl(TAPE)]).dropna()
    g = g.join(T.groupby("kind").agg(sampled=("fills", "size"), fills_a_minute=("a_minute", "median"), median_fill=("median_usd", "median"), from_1k_fills=("usd_from_1k_fills", "median"), takers=("takers", "median"), top5_share=("top5_share", "median")))
    print(f"markets with volume in the last 24 h: {len(M):,} | ${M.vol24.sum() / 1e6:.1f}M | sports {M.vol24[M.kind.str.startswith('sports')].sum() / M.vol24.sum():.0%}, crypto up/down {M.vol24[M.kind.str.startswith('crypto up')].sum() / M.vol24.sum():.0%}")
    print(g.sort_values("usd_24h", ascending=False).head(22).round({"usd_24h": 0, "usd_per_market": 0, "liquidity": 0, "spread": 3, "fills_a_minute": 1, "median_fill": 1, "from_1k_fills": 2, "takers": 0, "top5_share": 2}).to_string())


def sources():
    """Where the money is by the public source a market settles on: the places where an outcome can become known
    from one site at one moment."""
    pd.set_option("display.width", 250)
    M = pd.DataFrame(config.read_jsonl(OUT))
    for label, d in (("not sports", M[~M.kind.str.startswith("sports")]), ("sports", M[M.kind.str.startswith("sports")])):
        g = d.groupby("source").agg(markets=("id", "size"), usd_24h=("vol24", "sum"), kinds=("kind", lambda x: ", ".join(sorted(set(x))[:3])), example=("question", "first"))
        print(f"\n{label}:")
        print(g.sort_values("usd_24h", ascending=False).head(45 if label == "not sports" else 12).round(0).to_string())


if __name__ == "__main__":
    {"markets": markets, "tape": tape, "report": report, "sources": sources}[sys.argv[1]]()
