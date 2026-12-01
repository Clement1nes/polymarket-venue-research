"""Following Polymarket's jumps onto Kalshi: every sharp Polymarket move on a market Kalshi also lists, right or wrong.
python scripts/xlag_jumps.py run|report      (resumable; Polymarket books from the archive, Kalshi's public tape)

PAIRS are the same question on both venues. For each pair, over the time both were open:

  jump       Polymarket's displayed price moved 6c in a minute or 8c in two (a candidate), and its recorded book then
             gives t0: the first second the mid was 5c from where it stood 10 s earlier. One per 10 minutes.
  the rule   from t0 + d, buy the jump's direction on Kalshi whenever a Kalshi offer is 3c or more below Polymarket's
             mid of one second earlier, for the next two minutes. What is known when: only prices.
  counted    Kalshi's tape has no book, so the buys counted are the ones other takers made under that rule: a lower
             bound on what stood there. Each is valued at Kalshi's own price 10 minutes after the jump (median trade
             of minutes 8-12), less Kalshi's taker fee on the way in, and separately at how the market resolved.

A jump that reversed counts against the rule like any other.
"""
import json
import sys

import numpy as np
import pandas as pd
import requests

from polybt import book, config, jumps, ladder, bookarchive, xlag

OUT = config.DATA / "xlag_jumps.jsonl"
DELAYS, EDGE, FOLLOW_S, MARK = (1, 3, 5, 10, 30), 0.03, 120, (480, 720)
SINCE = int(pd.Timestamp("2026-09-26 12:00", tz="UTC").timestamp())
PAIRS = [  # (story, Polymarket market id, Kalshi ticker)
    ("Jensen out", 6976273, "KXCEONVDA-01JAN33-12NOV26"), ("Jensen out", 6975664, "KXCEONVDA-01JAN33-13NOV26"),
    ("Jensen out", 6975353, "KXCEONVDA-01JAN33-14NOV26"), ("Jensen out", 6975354, "KXCEONVDA-01JAN33-01DEC26"),
    ("Jensen out", 6882826, "KXCEONVDA-01JAN33-01JAN27"), ("Jensen out", 6935440, "KXCEONVDA-01JAN33-01JAN28"),
    ("Jensen back", 6998285, "KXJOINJENSENHUANG-27JAN-NVDA"), ("Trump calls for Jensen", 7152197, "KXTRUMPHUANGBACK-27JAN01-26DEC01"),
    ("Zacharia out", 5650402, "KXZACHARIAOUT-26OCT-26NOV01"), ("Zacharia out", 5650403, "KXZACHARIAOUT-26OCT-27JAN01"),
    ("Guilfoyle out", 5151886, "KXGUILFOYLEOUT-26OCT-26NOV01"), ("Guilfoyle out", 5151888, "KXGUILFOYLEOUT-26OCT-27JAN01"),
]


_more = config.DATA / "xlag_pairs_out.json"          # "X out as Y" twins paired by person and deadline (25 Nov): one Polymarket market per Kalshi market
if _more.exists():
    PAIRS += [(r["story"], r["pm"], r["kalshi"]) for r in json.loads(_more.read_text(encoding="utf-8")) if (r["pm"], r["kalshi"]) not in {(p, k) for _, p, k in PAIRS}]


def candidates(p: pd.Series) -> list:
    """Minutes (epoch s) just before the displayed price moved 6c in one minute or 8c in two; one per 10 minutes."""
    t, v, out, quiet = p.index.to_numpy(), p.to_numpy(), [], -1
    for i in range(2, len(t)):
        if t[i] > quiet and (abs(v[i] - v[i - 1]) >= .06 or abs(v[i] - v[i - 2]) >= .08) and t[i] - t[i - 2] <= 300:
            out.append(int(t[i - 2]))
            quiet = t[i] + 600
    return out


def run():
    done = {(r["pm"], r["kalshi"], r["tm"]) for r in config.read_jsonl(OUT)}
    with config.open_jsonl(OUT) as out:
        for story, pm, kt in PAIRS:
            m = requests.get(f"https://gamma-api.polymarket.com/markets/{pm}", timeout=60).json()
            km = requests.get(f"{xlag.KALSHI}/markets/{kt}", timeout=60).json()["market"]
            token = json.loads(m["clobTokenIds"])[0]
            a = int(max(pd.Timestamp(m["createdAt"]).timestamp(), pd.Timestamp(km["open_time"]).timestamp())) + 600
            b = int(min(pd.Timestamp(m.get("closedTime") or "2100-01-01", tz="UTC").timestamp(), pd.Timestamp(km["close_time"]).timestamp())) - 720
            a = max(a, SINCE)                                    # Kalshi's live tape starts 26 Sep 2026
            if b <= a:
                continue
            try:                                                 # five days a request: the endpoint thins longer spans
                px = pd.concat([jumps.minute_prices(token, c, min(c + 5 * 86400, b)) for c in range(a, b, 5 * 86400)])
            except requests.RequestException:
                continue
            cands = [c for c in candidates(px[~px.index.duplicated()]) if a <= c <= b]
            print(f"{story:24s} {pm} ~ {kt}: {len(cands)} candidate jumps", flush=True)
            for tm in cands:
                if (pm, kt, tm) in done:
                    continue
                rec = {"story": story, "pm": pm, "kalshi": kt, "tm": tm, "status": "no book"}
                grid = np.arange(tm - 60, tm + 240)
                paths = bookarchive.l2_paths(token, int(grid[0] - 120) * 10**6, int(grid[-1] + 800) * 10**6)
                l2 = book.load_l2(paths) if paths else None
                if l2:
                    mids = pd.Series([x if x is not None else np.nan for x in book.book_states(
                        l2, (grid * 10**6).tolist(), view=lambda bb, aa: (max(bb) + min(aa)) / 2 / book.SCALE if bb and aa else np.nan)], dtype=float).ffill().to_numpy()
                    t0 = ladder.first_shift(mids, grid)
                    rec["status"] = "no 5c move in the book"
                    if t0 is not None:
                        i = int(np.searchsorted(grid, t0))
                        up = bool(mids[i] > mids[i - 10])
                        k = xlag.kalshi_trades(kt, t0 - 600, t0 + MARK[1])
                        x = xlag.against_polymarket(k, token, True, 1.0)
                        x["dt"] = x.ts - t0
                        side = np.where(up, x.yes, 1 - x.yes)                                  # Kalshi's price of the jump's direction
                        mark = np.median(side[(x.dt >= MARK[0]).to_numpy()]) if (x.dt >= MARK[0]).any() else np.nan
                        pre = side[(x.dt < -2).to_numpy()]
                        won = {"yes": True, "no": False}.get(km.get("result") or "")
                        rec.update(status="ok", t0=int(t0), up=up, pm_before=float(mids[i - 10]), pm_60s=float(mids[min(i + 60, len(mids) - 1)]),
                                   k_before=float(pre[-1]) if len(pre) else None, k_mark=None if np.isnan(mark) else float(mark),
                                   k_first_5c=next((float(d) for d, s in zip(x.dt, side) if d > -120 and len(pre) and s >= pre[-1] + .05), None), buys={})
                        f = x[(x.taker_side == ("yes" if up else "no")) & (x.dt <= FOLLOW_S) & ((x.pm_bid + x.pm_ask) / 2 - x.p >= EDGE)]
                        for d in DELAYS:
                            g = f[f.dt >= d]
                            fee = xlag.KALSHI_FEE * g.p * (1 - g.p)
                            rec["buys"][str(d)] = {"contracts": float(g.n.sum()), "cost": float((g.n * g.p).sum()),
                                                   "pnl_10min": None if np.isnan(mark) else float((g.n * (mark - g.p - fee)).sum()),
                                                   "pnl_resolved": None if won is None else float((g.n * ((1.0 if won == up else 0.0) - g.p - fee)).sum())}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print("   ", pd.Timestamp(tm, unit="s").strftime("%m-%d %H:%M"), rec["status"], "up" if rec.get("up") else "down" if "up" in rec else "",
                      rec.get("buys", {}).get("3"), flush=True)


def report():
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    print("candidates", len(R), R.status.value_counts().to_dict())
    ok = R[R.status == "ok"].copy()
    # one piece of news moves a story's sibling markets together: group jumps of a story within 2 minutes
    ok = ok.sort_values("t0")
    ok["moment"] = (ok.groupby("story").t0.diff().fillna(1e9) > 120).cumsum()
    lead = ok.dropna(subset=["k_first_5c"])
    print(f"jumps with a book {len(ok)} in {ok.moment.nunique()} news moments | Kalshi's first 5c move relative to Polymarket's t0 (s): "
          f"{lead.k_first_5c.describe(percentiles=[.25, .5, .75]).round(1).to_dict()} | Kalshi first in {int((lead.k_first_5c < 0).sum())} of {len(lead)}")
    rows = []
    for d in map(str, DELAYS):
        b = pd.DataFrame([{"moment": m, **r[d]} for m, r in zip(ok.moment, ok.buys)]).groupby("moment").sum(min_count=1)
        t = b[b.contracts > 0]
        rows.append({"from t0 +": f"{d} s", "moments with buys": len(t), "cost": t.cost.sum(), "pnl at +10 min": t.pnl_10min.sum(), "moments up / down at +10 min": f"{int((t.pnl_10min > 0).sum())} / {int((t.pnl_10min < 0).sum())}",
                     "pnl at resolution": t.pnl_resolved.sum(), "worst moment (+10 min)": t.pnl_10min.min(), "best moment": t.pnl_10min.max()})
    print("\nthe rule's buys on Kalshi, as other takers made them:")
    print(pd.DataFrame(rows).round(0).to_string(index=False))
    d = "3"
    ok["pnl"] = [r[d]["pnl_10min"] for r in ok.buys]
    ok["cost"] = [r[d]["cost"] for r in ok.buys]
    g = ok.groupby("moment").agg(story=("story", "first"), when=("t0", lambda s: pd.Timestamp(int(s.min()), unit="s").strftime("%m-%d %H:%M:%S")), markets=("pm", "size"), up=("up", "first"),
                                 pm_before=("pm_before", "first"), pm_60s=("pm_60s", "first"), k_before=("k_before", "first"), k_mark=("k_mark", "first"), cost=("cost", "sum"), pnl=("pnl", "sum"))
    print("\nevery news moment, buys from t0 + 3 s:")
    print(g.round(2).to_string(index=False))
    by = g.groupby("story").agg(moments=("pnl", "size"), cost=("cost", "sum"), pnl=("pnl", "sum"))
    print("\nby story:")
    print(by.round(0).to_string())


QUOTES = config.DATA / "xlag_quotes.jsonl"


def kalshi_minutes(ticker: str, a: int, b: int) -> dict:
    """end-of-minute epoch -> (yes bid, yes ask) at that moment, from Kalshi's one-minute candlesticks."""
    r = requests.get(f"{xlag.KALSHI}/series/{ticker.split('-')[0]}/markets/{ticker}/candlesticks", params={"start_ts": a, "end_ts": b, "period_interval": 1}, timeout=60)
    if r.status_code != 200:
        return {}
    out = {}
    for c in r.json().get("candlesticks", []):
        bid, ask = (c.get("yes_bid") or {}).get("close_dollars"), (c.get("yes_ask") or {}).get("close_dollars")
        if bid is not None and ask is not None:
            out[int(c["end_period_ts"])] = (float(bid), float(ask))
    return out


def quotes():
    """The rule at Kalshi's QUOTED prices: at the first minute mark at least 3 s after the jump (so 3-63 s late), buy
    the jump's direction at Kalshi's ask if it is 3c or more below Polymarket's mid of a second earlier; sell at
    Kalshi's bid ten minutes later; taker fee both ways. Jumps where Kalshi is not 3c below are kept as the control."""
    done = {(r["pm"], r["kalshi"], r["t0"]) for r in config.read_jsonl(QUOTES)}
    tokens = {}
    with config.open_jsonl(QUOTES) as out:
        for r in (x for x in config.read_jsonl(OUT) if x["status"] == "ok"):
            if (r["pm"], r["kalshi"], r["t0"]) in done:
                continue
            if r["pm"] not in tokens:
                tokens[r["pm"]] = json.loads(requests.get(f"https://gamma-api.polymarket.com/markets/{r['pm']}", timeout=60).json()["clobTokenIds"])[0]
            E = (r["t0"] + 3 + 59) // 60 * 60                           # the first minute mark at or after t0 + 3 s
            q = kalshi_minutes(r["kalshi"], E - 180, E + 720)
            rec = {"story": r["story"], "pm": r["pm"], "kalshi": r["kalshi"], "t0": r["t0"], "up": r["up"], "delay_s": E - r["t0"], "status": "no Kalshi quote"}
            if E in q and E + 600 in q:
                paths = bookarchive.l2_paths(tokens[r["pm"]], (E - 121) * 10**6, E * 10**6)
                l2 = book.load_l2(paths) if paths else None
                st = book.book_states(l2, [(E - 1) * 10**6])[0] if l2 else None
                if st and st[0] and st[1]:
                    mid = (st[0][0][0] + st[1][0][0]) / 2 / book.SCALE
                    side = lambda bid, ask: (ask, bid) if r["up"] else (1 - bid, 1 - ask)      # noqa: E731  (price to buy the direction, price to sell it)
                    buy, _ = side(*q[E])
                    _, sell = side(*q[E + 600])
                    fee = xlag.KALSHI_FEE * (buy * (1 - buy) + sell * (1 - sell))
                    rec.update(status="ok", pm_mid=mid if r["up"] else 1 - mid, buy=buy, sell=sell, spread=q[E][1] - q[E][0], net=sell - buy - fee,
                               pm_before=r["pm_before"] if r["up"] else 1 - r["pm_before"])
                else:
                    rec["status"] = "no Polymarket book"
            out.write(json.dumps(rec) + "\n")
            out.flush()
    Q = pd.DataFrame(config.read_jsonl(QUOTES))
    print("jumps", len(Q), Q.status.value_counts().to_dict())
    ok = Q[Q.status == "ok"].sort_values("t0").copy()
    ok["moment"] = (ok.groupby("story").t0.diff().fillna(1e9) > 120).cumsum()
    ok["gap"], ok["jump"] = ok.pm_mid - ok.buy, ok.pm_mid - ok.pm_before
    pd.set_option("display.width", 250)

    def line(label, x):
        m = x.groupby(["story", "moment"]).net.mean()
        if len(m):
            print(f"{label:62s} markets {len(x):3d} | moments {len(m):3d} in {x.story.nunique():2d} stories | net per contract: mean {m.mean():+.3f}, median {m.median():+.3f}, "
                  f"up {int((m > 0).sum())} / down {int((m < 0).sum())}, worst {m.min():+.2f}, best {m.max():+.2f}")

    print("\nbuy at Kalshi's ask at the next minute mark, sell at its bid 10 minutes later, taker fee both ways:")
    line("Kalshi's ask 3c+ below Polymarket's mid", ok[ok.gap >= EDGE])
    line("... and Polymarket had moved 10c+", ok[(ok.gap >= EDGE) & (ok.jump >= .10)])
    line("... 10c+, entered within 20 s of the jump", ok[(ok.gap >= EDGE) & (ok.jump >= .10) & (ok.delay_s <= 20)])
    line("... 10c+, entered 21-63 s after the jump", ok[(ok.gap >= EDGE) & (ok.jump >= .10) & (ok.delay_s > 20)])
    line("Kalshi's ask 10c+ below Polymarket's mid", ok[ok.gap >= .10])
    line("control: Kalshi's ask not 3c below Polymarket's mid", ok[ok.gap < EDGE])
    t = ok[(ok.gap >= EDGE)].sort_values("net")
    print("\nevery jump where Kalshi's ask was 3c+ below Polymarket's mid:")
    print(t.assign(when=pd.to_datetime(t.t0, unit="s").dt.strftime("%m-%d %H:%M:%S"))[["story", "when", "up", "delay_s", "pm_before", "pm_mid", "buy", "sell", "spread", "net"]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report, "quotes": quotes}[sys.argv[1]]()
