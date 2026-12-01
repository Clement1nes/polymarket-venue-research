"""The afternoon favourite in daily temperature markets: python scripts/weather_peak.py obs|run|report

"Will the highest temperature in Warsaw be 14°C on November 3?" settles on the highest routine METAR report of the
city's airport for the local day. By mid-afternoon the day's high has usually been reported already, so the bracket
that holds the running maximum is the likely winner hours before the market closes.

  obs     weather only, no prices: for every city-day with markets (whole-degree Celsius stations), the running
          maximum at each local hour and whether it was the day's final maximum. -> data/weather_peak_obs.jsonl
  run     at local H:10 for H in HOURS, the bracket that holds the running maximum (reports stamped H:05 or
          earlier): buy up to $100 of its Yes at the recorded offers, at 97c or less, taker fee paid, held to
          settlement (Polymarket's own, so a corrected report or a misread rule is a loss). Also recorded: the best
          bid and offer. -> data/weather_peak.jsonl
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from polybt import book, config, metar, bookarchive

OBS, OUT = config.DATA / "weather_peak_obs.jsonl", config.DATA / "weather_peak.jsonl"
HOURS, USD, LIMIT, LAG_S = (12, 13, 14, 15, 16, 17, 18, 19, 20), 100.0, 0.97, 300
FILES = ("other_all_2026-10-02_2026-10-25.parquet", "other_all_2026-10-25_2026-11-17.parquet")
S = book.SCALE


def holder(brackets: list, top: int):
    """Index of the bracket [(kind, N)] that holds a maximum of `top`, else None."""
    for i, (kind, n) in enumerate(brackets):
        if (kind == "exact" and top == n) or (kind == "below" and top <= n) or (kind == "above" and top >= n):
            return i
    return None


def events() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(config.DATA / f) for f in FILES]).drop_duplicates("market_id")
    w = d[d.question.str.contains("highest temperature", na=False) & d.question.str.contains("°C", na=False) & ((d.final >= .97) | (d.final <= .03))].copy()
    w["b"] = w.question.map(metar.bracket_of)
    w["city"] = w.question.str.extract(r"highest temperature in (.+?) be ")[0]
    return w.dropna(subset=["b"])


def obs():
    w = events()
    done = {r["event_id"] for r in config.read_jsonl(OBS)}
    sess = requests.Session()
    groups = [(eid, g) for eid, g in w.groupby("event_id") if eid not in done]
    print("city-days", w.event_id.nunique(), "| to do", len(groups), flush=True)

    def station(x):
        try:
            return metar.station_of(sess.get(f"https://gamma-api.polymarket.com/markets/{x[1].market_id.iloc[0]}", timeout=60).json().get("description", ""))
        except Exception:
            return None

    with config.open_jsonl(OBS) as out, ThreadPoolExecutor(6) as pool:
        for (eid, g), st in zip(groups, pool.map(station, groups)):
            rec = {"event_id": eid, "city": g.city.iloc[0], "status": "no station"}
            if st:
                icao, day0 = st
                t0 = int(day0.timestamp())
                try:
                    o = metar.reports(icao, "2026-10-01", "2026-11-18")
                except Exception as e:
                    rec["status"] = f"no reports ({type(e).__name__})"
                    o = None
                if o is not None:
                    o = o[(o.ts >= t0) & (o.ts < t0 + 86400)]
                    won = g[g.final >= .97]
                    rec.update(status="ok" if len(o) >= 20 and len(won) == 1 else "thin reports" if len(o) < 20 else "no single winner", icao=icao, day0=t0, reports=len(o))
                    if rec["status"] == "ok":
                        br = g.b.tolist()
                        rec.update(final=int(o.temp.max()), settled_as_reports=bool(holder(br, int(o.temp.max())) == g.index.get_loc(won.index[0])),
                                   at={str(h): int(x.temp.max()) for h in HOURS if len(x := o[o.ts <= t0 + h * 3600 + 600 - LAG_S])},
                                   peak_hour=float((o.ts[o.temp == o.temp.max()].iloc[0] - t0) / 3600))
            out.write(json.dumps(rec) + "\n")
    R = pd.DataFrame(config.read_jsonl(OBS))
    ok = R[R.status == "ok"]
    print(R.status.value_counts().to_dict(), "| cities", ok.city.nunique(), "| settled as the archive's reports say:", f"{ok.settled_as_reports.mean():.1%}")
    rows = [{"local hour": h, "city-days": int(ok["at"].map(lambda a: str(h) in a).sum()),
             "running max is the final max": float(np.mean([a[str(h)] == f for a, f in zip(ok["at"], ok.final) if str(h) in a])),
             "final is 1 higher": float(np.mean([f - a[str(h)] == 1 for a, f in zip(ok["at"], ok.final) if str(h) in a])),
             "2+ higher": float(np.mean([f - a[str(h)] >= 2 for a, f in zip(ok["at"], ok.final) if str(h) in a]))} for h in HOURS]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("hour of the first report at the day's maximum:", ok.peak_hour.describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_dict())


def run():
    w = events()
    O = {r["event_id"]: r for r in config.read_jsonl(OBS) if r["status"] == "ok"}
    done = {r["event_id"] for r in config.read_jsonl(OUT)}
    groups = [(eid, g) for eid, g in w.groupby("event_id") if eid in O and eid not in done]
    groups = [groups[i] for i in np.random.default_rng(0).permutation(len(groups))]         # a fixed random order
    print("city-days", len(O), "| to do", len(groups), flush=True)

    def files(x):
        eid, g = x
        o, br = O[eid], g.b.tolist()
        need = sorted({holder(br, o["at"][str(h)]) for h in HOURS if str(h) in o["at"]} - {None})
        return {i: bookarchive.l2_paths(g.token_a.iloc[i], (o["day0"] + HOURS[0] * 3600) * 10**6, (o["day0"] + HOURS[-1] * 3600 + 700) * 10**6) for i in need}

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(3) as pool:
        for (eid, g), paths in zip(groups, pool.map(files, groups)):
            o, br = O[eid], g.b.tolist()
            l2 = {i: book.load_l2(p) if p else None for i, p in paths.items()}
            rec = {"event_id": eid, "city": o["city"], "day0": o["day0"], "final": o["final"], "at": {}}
            for h in HOURS:
                i = holder(br, o["at"][str(h)]) if str(h) in o["at"] else None
                if i is None or not l2.get(i):
                    continue
                st = book.book_states(l2[i], [(o["day0"] + h * 3600 + 600) * 10**6])[0]
                if not st:
                    continue
                m = g.iloc[i]
                shares, cost, weight = book.fak_buy(st[1], USD, round(LIMIT * S))
                rec["at"][str(h)] = {"question": m.question, "won": bool(m.final >= .97), "top": o["at"][str(h)], "bid": st[0][0][0] / S if st[0] else None, "ask": st[1][0][0] / S if st[1] else None,
                                     "shares": shares, "cost": cost, "fee": book.fee(float(m.fee_rate or 0), weight)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            a = rec["at"].get("16", {})
            print(f"{o['city'][:18]:18s} {pd.Timestamp(o['day0'], unit='s'):%m-%d} 16:10 running max {a.get('top')} final {o['final']} ask {a.get('ask')} won {a.get('won')}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    R["week"] = pd.to_datetime(R.day0, unit="s").dt.strftime("%G-w%V")
    print("city-days", len(R), "| cities", R.city.nunique())
    rows = []
    for h in map(str, HOURS):
        d = R[R["at"].map(lambda a: h in a)]
        X = pd.DataFrame(d["at"].map(lambda a: a[h]).tolist(), index=d.index)
        X["pnl"] = X.shares * X.won - X.cost - X.fee
        t = X[X.cost > 0]
        day = t.pnl.groupby(d.day0.loc[t.index] // 86400).sum()            # days are the unit: one front crosses many cities
        boot = [day.sample(len(day), replace=True, random_state=i).sum() for i in range(2000)] if len(day) else [0]
        rows.append({"local time": f"{h}:10", "city-days": len(X), "offer at 97c or less": len(t), "avg price": t.cost.sum() / max(t.shares.sum(), 1), "won": t.won.mean() if len(t) else 0,
                     "all holders won": X.won.mean(), "spent": t.cost.sum(), "pnl": t.pnl.sum(), "return": t.pnl.sum() / max(t.cost.sum(), 1),
                     "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "days up/down": f"{int((day > 0).sum())} / {int((day < 0).sum())}"})
    print(f"\nup to ${USD:.0f} of the bracket holding the running maximum, offers at {LIMIT:.0%} or less, fee paid, held to settlement:")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for h in ("14", "16"):
        d = R[R["at"].map(lambda a: h in a)]
        X = pd.DataFrame(d["at"].map(lambda a: a[h]).tolist(), index=d.index).assign(city=d.city, week=d.week)
        X["pnl"] = X.shares * X.won - X.cost - X.fee
        t = X[X.cost > 0].assign(band=lambda x: pd.cut(x.ask, [0, .3, .5, .7, .85, .97]))
        print(f"\n{h}:10 by the best offer:")
        print(t.groupby("band", observed=True).agg(n=("pnl", "size"), ask=("ask", "mean"), won=("won", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).round(3).to_string())
        print(f"{h}:10 by week:")
        print(t.groupby("week").agg(n=("pnl", "size"), won=("won", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent).round(3).to_string())
        c = t.groupby("city").agg(n=("pnl", "size"), won=("won", "mean"), spent=("cost", "sum"), pnl=("pnl", "sum")).assign(ret=lambda g: g.pnl / g.spent)
        print(f"{h}:10 cities up {int((c.pnl > 0).sum())}, down {int((c.pnl < 0).sum())}; best and worst:")
        print(pd.concat([c.nlargest(4, "pnl"), c.nsmallest(4, "pnl")]).round(3).to_string())


if __name__ == "__main__":
    {"obs": obs, "run": run, "report": report}[sys.argv[1]]()
