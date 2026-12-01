"""Kalshi jumps first, Polymarket's book lags: election night, simulated against Polymarket's recorded book.
python scripts/xlag_election.py run|report      (resumable; Kalshi's public tape, Polymarket L2 from the archive)

Every House, Senate and governor race of 3 Nov 2026 that both venues listed, each party's market, 23:00 UTC on
3 Nov to 12:00 on 4 Nov.

  signal    a Kalshi trade 5c from the last trade of 10+ s earlier (at most 5 min old), confirmed when 100 contracts
            have traded that far away within 5 s; t0 is that moment. One per market per 10 minutes.
  entry     d seconds later, buy the move's side on Polymarket (Yes if Kalshi rose, No if it fell) at the recorded
            offers, cheapest first, never above Kalshi's new price less 3c, up to $1,000.
  exit      sell the shares into Polymarket's recorded bids ten minutes after entry. Taker fee both ways.
  placebo   the same order five minutes BEFORE the Kalshi move, same side and limit: what the rule makes with no signal.

Fills are real resting size; nothing is assumed about being first, because the order arrives d seconds after a
public Kalshi trade and takes what the recording shows was still there.
"""
import json
import re
import sys

import numpy as np
import pandas as pd

from polybt import book, config, races, bookarchive, xlag

OUT = config.DATA / "xlag_election.jsonl"
NIGHT = (int(pd.Timestamp("2026-11-03 23:00", tz="UTC").timestamp()), int(pd.Timestamp("2026-11-04 12:00", tz="UTC").timestamp()))
DELAYS, JUMP, CONFIRM, EDGE, USD, HOLD_S, PLACEBO_S = (1, 3, 10), 0.05, 100, 0.03, 1000.0, 600, -300


def kalshi_events() -> dict:
    """(office, place) -> Kalshi event ticker, from Kalshi's own series list."""
    abbr = {v: k for k, v in races.STATES.items()}
    S = {s["ticker"] for s in json.loads((config.DATA / "kalshi_series.json").read_text(encoding="utf-8"))}
    out = {}
    for r in config.read_jsonl(config.DATA / "election_races.jsonl"):
        if r["office"] == "house":
            st, n = r["place"].split("-")
            c = [t for t in (f"HOUSE{st}{int(n)}", f"HOUSE{st}{n}") if t in S]
        else:
            st = abbr.get(r["place"])
            c = [t for t in ((f"SENATE{st}",) if r["office"] == "senate" else (f"GOVPARTY{st}",)) if t in S]
        if c:
            out[(r["office"], r["place"])] = c[0] + "-26"
    return out


def signals(k: pd.DataFrame) -> list:
    """(t0, up, Kalshi's new Yes price) for each confirmed jump in one market's tape."""
    ts, px, n = k.ts.to_numpy(), k.yes.to_numpy(), k.n.to_numpy()
    out, quiet = [], -1.0
    for i in range(len(ts)):
        if ts[i] <= quiet:
            continue
        prev = int(np.searchsorted(ts, ts[i] - 10, side="right")) - 1
        if prev < 0 or ts[i] - ts[prev] > 300 or abs(px[i] - px[prev]) < JUMP - 1e-9:
            continue
        up, cum = px[i] > px[prev], 0.0
        for j in range(i, len(ts)):
            if ts[j] - ts[i] > 5:
                break
            if (px[j] - px[prev]) * (1 if up else -1) >= JUMP - 1e-9:
                cum += n[j]
                if cum >= CONFIRM:
                    out.append((float(ts[j]), bool(up), float(px[j])))
                    quiet = ts[j] + 600
                    break
    return out


def round_trip(state_in, state_out, yes: bool, limit: float, fee_rate: float) -> dict | None:
    """Buy up to USD of one side at offers at or below `limit`, then sell those shares into the later bids."""
    if not state_in or not state_out:
        return None
    S = book.SCALE
    offers = [(p / S, s) for p, s in state_in[1]] if yes else [((S - p) / S, s) for p, s in state_in[0]]
    bids = [(p / S, s) for p, s in state_out[0]] if yes else [((S - p) / S, s) for p, s in state_out[1]]
    shares = cost = fee = 0.0
    for p, s in offers:
        if p > limit + 1e-9 or cost + fee >= USD:
            break
        unit = p + fee_rate * p * (1 - p)
        q = min(s, (USD - cost - fee) / unit)
        shares, cost, fee = shares + q, cost + q * p, fee + q * fee_rate * p * (1 - p)
    if shares <= 0:
        return None
    left, got = shares, 0.0
    for p, s in bids:
        q = min(s, left)
        got += q * (p - fee_rate * p * (1 - p))
        left -= q
        if left <= 1e-9:
            break
    return {"shares": shares, "spent": cost + fee, "avg": cost / shares, "back": got, "unsold": left, "pnl": got - cost - fee}


def run():
    K = kalshi_events()
    R = {(r["office"], r["place"]): r for r in config.read_jsonl(config.DATA / "election_races.jsonl")}
    done = {(r["office"], r["place"], r["party"]) for r in config.read_jsonl(OUT)}
    print("races on both venues:", len(K), flush=True)
    with config.open_jsonl(OUT) as out:
        for key, ev in sorted(K.items()):
            for party, m in R[key]["markets"].items():
                if (*key, party) in done:
                    continue
                rec = {"office": key[0], "place": key[1], "party": party, "kalshi": f"{ev}-{party}", "winner": R[key]["winner"], "signals": []}
                k = xlag.kalshi_trades(rec["kalshi"], *NIGHT)
                rec["kalshi_trades"], sig = len(k), signals(k) if len(k) else []
                if sig:
                    try:
                        paths = bookarchive.l2_paths(m["token"], (NIGHT[0] - 600) * 10**6, (NIGHT[1] + 1200) * 10**6)
                    except bookarchive.ArchiveAuthError as e:
                        print("stopped:", e)
                        return
                    l2 = book.load_l2(paths) if paths else None
                    if l2:
                        qs = sorted({int((t0 + d + h) * 1e6) for t0, _, _ in sig for d in (*DELAYS, PLACEBO_S) for h in (0, HOLD_S)})
                        st = dict(zip(qs, book.book_states(l2, qs)))
                        for t0, up, kp in sig:
                            limit = (kp if up else 1 - kp) - EDGE
                            s = {"t0": t0, "up": up, "kalshi_px": kp}
                            for d in (*DELAYS, PLACEBO_S):
                                s[str(d)] = round_trip(st[int((t0 + d) * 1e6)], st[int((t0 + d + HOLD_S) * 1e6)], up, limit, m["fee_rate"])
                            rec["signals"].append(s)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                got = [s["1"] for s in rec["signals"] if s["1"]]
                print(f"{key[0]:8s} {key[1]:16s} {party} trades {rec['kalshi_trades']:7,d} signals {len(sig):3d} filled {len(got):3d} pnl ${sum(g['pnl'] for g in got):9.2f}", flush=True)


def report():
    pd.set_option("display.width", 250)
    recs = config.read_jsonl(OUT)
    rows = [{"office": r["office"], "place": r["place"], "party": r["party"], "t0": s["t0"], "up": s["up"], **{f"{k}@{d}": (s[d] or {}).get(k) for d in map(str, (*DELAYS, PLACEBO_S)) for k in ("pnl", "spent")}}
            for r in recs for s in r["signals"]]
    T = pd.DataFrame(rows)
    print(f"markets {len(recs)} | with Kalshi trades {sum(r['kalshi_trades'] > 0 for r in recs)} | Kalshi signals {len(T)} in {T.groupby(['office', 'place']).ngroups} races")
    T = T.sort_values("t0")
    T["moment"] = T.groupby(["office", "place"]).t0.transform(lambda s: (s.diff().fillna(1e9) > 60).cumsum())       # a race's two markets move together
    out = []
    for d in map(str, (*DELAYS, PLACEBO_S)):
        f = T.dropna(subset=[f"pnl@{d}"])
        g = f.groupby(["office", "place", "moment"])[[f"pnl@{d}", f"spent@{d}"]].sum()
        boot = [g[f"pnl@{d}"].sample(len(g), replace=True, random_state=i).sum() for i in range(2000)] if len(g) else [0]
        out.append({"order sent": "5 min BEFORE the Kalshi move (placebo)" if d == str(PLACEBO_S) else f"{d} s after", "signals filled": len(f), "moments": len(g), "spent": g[f"spent@{d}"].sum(), "pnl": g[f"pnl@{d}"].sum(),
                    "return": g[f"pnl@{d}"].sum() / max(g[f"spent@{d}"].sum(), 1), "moments up": int((g[f"pnl@{d}"] > 0).sum()), "down": int((g[f"pnl@{d}"] < 0).sum()),
                    "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5)})
    print("\nbuy on Polymarket after a Kalshi jump, sell 10 minutes later, $1,000 a signal, fees both ways:")
    print(pd.DataFrame(out).round(3).to_string(index=False))
    f = T.dropna(subset=["pnl@1"])
    print("\nby office, 1 s after:")
    print(f.groupby("office").agg(signals=("pnl@1", "size"), spent=("spent@1", "sum"), pnl=("pnl@1", "sum"), up=("pnl@1", lambda s: int((s > 0).sum())), down=("pnl@1", lambda s: int((s < 0).sum()))).round(0).to_string())
    print("\nbest and worst signals, 1 s after:")
    f = f.assign(when=pd.to_datetime(f.t0, unit="s").dt.strftime("%d %H:%M:%S"))
    print(pd.concat([f.nsmallest(6, "pnl@1"), f.nlargest(6, "pnl@1")])[["office", "place", "party", "when", "up", "spent@1", "pnl@1", "pnl@10", f"pnl@{PLACEBO_S}"]].round(0).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
