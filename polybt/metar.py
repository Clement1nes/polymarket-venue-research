"""An information source upstream of X: the weather station itself.

Polymarket's "highest temperature in <city> on <date>" markets settle on the highest routine METAR report of a
named airport station during the local day, rounded to a whole degree (the market text gives the station and a
link to the Aviation Weather Center feed). Those reports are public minutes after they are made. So during the
day some outcomes become certain before the market closes:

  "be N°C" (exactly)       is dead once a report shows N+1 or more
  "be N°C or below"        is dead once a report shows N+1 or more
  "be N°C or higher"       is certain once a report shows N or more

The test: `delay` seconds after the report that settles a bracket, is the sure side still on offer at 99c or
less? If so buy it (up to USD), pay the fee, hold to settlement. Settlement is Polymarket's own, so a wrong
reading of the rule, a corrected report or a difference between archives shows up as a loss, not as an assumption.

Reports come from the Iowa Environmental Mesonet archive, which stores the observation time, not the time a
report reached the public: `delay` stands for that gap and is the one thing here a recording cannot pin down.
Only stations reporting whole degrees Celsius (no US stations) are used.
"""
import io
import re

import numpy as np
import pandas as pd
import requests

from . import book, config, bookarchive

USD = 100.0
DELAYS_S = (60, 300, 900)
SURE_LIMIT = 0.99


def station_of(description: str):
    """(ICAO code, start of the local observation day in UTC as hours after 00:00 UTC of that date) from the market
    text. The feed link ends its 30-hour window 3 h after local midnight following the observation date."""
    m = re.search(r"metar\?ids=([A-Z]{4})&format=raw&date=(\d{4}-\d\d-\d\d)T(\d\d):(\d\d)", description)
    if not m:
        return None
    end = pd.Timestamp(f"{m.group(2)}T{m.group(3)}:{m.group(4)}:00Z")
    return m.group(1), end - pd.Timedelta(hours=27)          # local midnight at the start of the observation date


def reports(icao: str, start: str, end: str) -> pd.DataFrame:
    """Routine reports of one station: ts (epoch s), temp (whole °C from the body of the report)."""
    path = config.DATA / "metar" / f"{icao}_{start}_{end}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", timeout=120, params={
            "station": icao, "data": "metar", "year1": a.year, "month1": a.month, "day1": a.day, "year2": b.year, "month2": b.month,
            "day2": b.day, "tz": "Etc/UTC", "format": "onlycomma", "latlon": "no", "missing": "M", "direct": "no", "report_type": "3"})
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
    d = pd.read_csv(path)
    return parse_reports(d.valid.tolist(), d.metar.tolist())


def parse_reports(valid: list, raw: list) -> pd.DataFrame:
    rows = []
    for v, text in zip(valid, raw):
        if not isinstance(text, str) or text.startswith("SPECI") or re.search(r"\bT[01]\d{7}\b", text):
            continue                                   # specials do not count; tenth-degree stations are not handled here
        m = re.search(r"\s(M?\d\d)/(?:M?\d\d)?\s", text + " ")
        if m:
            rows.append({"ts": int(pd.Timestamp(v, tz="UTC").timestamp()), "temp": -int(m.group(1)[1:]) if m.group(1)[0] == "M" else int(m.group(1))})
    return pd.DataFrame(rows, columns=["ts", "temp"])


def bracket_of(question: str):
    """('exact' | 'below' | 'above', N) from a highest-temperature question in °C, else None."""
    m = re.search(r"highest temperature in .+? be (-?\d+)°C( or below| or higher)? on ", question)
    return m and ({None: "exact", " or below": "below", " or higher": "above"}[m.group(2)], int(m.group(1)))


def certainties(brackets: list, obs: pd.DataFrame) -> list[dict]:
    """brackets: [(kind, N)], obs: the day's reports in time order. For each bracket the first report that settles
    it during the day: {bracket index, ts, yes_wins (False = dead)}. Exact brackets are never certain winners
    before the day ends."""
    out, done, top = [], set(), -999
    for r in obs.itertuples():
        top = max(top, r.temp)
        for i, (kind, n) in enumerate(brackets):
            if i in done:
                continue
            if kind in ("exact", "below") and top >= n + 1:
                out.append({"bracket": i, "ts": r.ts, "yes_wins": False})
                done.add(i)
            elif kind == "above" and top >= n:
                out.append({"bracket": i, "ts": r.ts, "yes_wins": True})
                done.add(i)
    return out


def sure_side_fill(bids: list, asks: list, yes_wins: bool, fee_rate: float) -> dict:
    """What buying the sure side costs right now: up to USD at 99c or less, and how many dollars were on offer there."""
    ladder = asks if yes_wins else [(book.SCALE - p, s) for p, s in bids]        # No is bought by hitting the Yes bids
    limit = round(SURE_LIMIT * book.SCALE)
    shares, cost, w = book.fak_buy(ladder, USD, limit)
    avail = sum(p / book.SCALE * s for p, s in ladder if p <= limit)
    return {"shares": shares, "cost": cost, "fee": book.fee(fee_rate, w), "available_usd": avail,
            "best": ladder[0][0] / book.SCALE if ladder else np.nan}


def run(events: pd.DataFrame, describe) -> pd.DataFrame:
    """events: the highest-temperature markets (market_id, event_id, question, token_a, final, fee_rate) of the
    chosen city-days. `describe(market_id)` returns the market text. One row per settled bracket and delay."""
    rows = []
    for eid, g in events.groupby("event_id"):
        st = station_of(describe(g.market_id.iloc[0]))
        if not st:
            continue
        icao, day0 = st
        obs = reports(icao, "2026-10-20", "2026-11-18")
        t0, t1 = int(day0.timestamp()), int((day0 + pd.Timedelta(days=1)).timestamp())
        obs = obs[(obs.ts >= t0) & (obs.ts < t1)]
        g = g.assign(b=g.question.map(bracket_of)).dropna(subset=["b"])
        for c in certainties(g.b.tolist(), obs):
            m = g.iloc[c["bracket"]]
            qs = [(c["ts"] + d) * 10**6 for d in DELAYS_S]
            paths = bookarchive.l2_paths(m.token_a, qs[0], qs[-1])
            l2 = book.load_l2(paths) if paths else None
            states = book.book_states(l2, qs) if l2 else [None] * len(qs)
            for d, stt in zip(DELAYS_S, states):
                rec = {"event_id": eid, "market_id": m.market_id, "station": icao, "question": m.question, "ts": c["ts"], "delay_s": d,
                       "yes_wins_expected": c["yes_wins"], "settled_as_expected": bool((m.final >= .97) == c["yes_wins"]), "status": "no book"}
                if stt is not None:
                    f = sure_side_fill(stt[0], stt[1], c["yes_wins"], m.fee_rate)
                    won = float(rec["settled_as_expected"])
                    rec.update(status="filled" if f["shares"] > 0 else "nothing at 99c or less", **f, pnl=f["shares"] * won - f["cost"] - f["fee"])
                rows.append(rec)
    return pd.DataFrame(rows)
