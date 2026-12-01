"""Price-touch markets at the second the level prints: python scripts/price_touch.py run|report   (resumable, free)

"Will Bitcoin reach $87,500 in October?" resolves Yes the moment any Binance one-minute candle of BTC/USDT in the
window has a High at or above the level ("dip to": a Low at or below). A running high only rises, so the second the
level trades on Binance the market is decided. Binance's own one-second candles (public bulk files) give that second.

For every such closed market on BTC or ETH inside the recorded books' span: the window from the question, the first
second in it whose 1 s candle reached the level (T = the END of that second: the print is public by then), and from
the recorded book what Yes still cost at T + d (ladder.ladder_take, 99c or less, taker fee).

Markets that resolved No had no touch and are counted, not traded. A market that resolved Yes with no touch found in
its window (or the reverse) is reported: it means the window or the level was read wrongly.
"""
import io
import json
import re
import sys
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from polybt import config, jumps, ladder, bookarchive

OUT = config.DATA / "price_touch.jsonl"
OFFSETS, PRICED = (-60, -10, -1, 0.5, 1, 2, 3, 5, 10, 30, 60, 300), 0.96
ET, SYMBOL = ZoneInfo("America/New_York"), {"Bitcoin": "BTCUSDT", "Ethereum": "ETHUSDT"}
MONTHS = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}
Q = re.compile(r"^Will (Bitcoin|Ethereum) (reach|dip to) \$([\d,\.]+)([kK]?) (.+)\?$")


def window(when: str, created: pd.Timestamp, year: int = 2026) -> tuple | None:
    """(start, end) epoch seconds of the window a question names. Days are whole days in New York."""
    day = lambda mo, d, y=year: pd.Timestamp(year=y, month=MONTHS[mo], day=int(d), tz=ET)      # noqa: E731
    m = re.fullmatch(r"on (\w+) (\d+)", when)
    if m and m.group(1) in MONTHS:
        a = day(m.group(1), m.group(2))
        return int(a.timestamp()), int((a + pd.Timedelta(days=1)).timestamp())
    m = re.fullmatch(r"(\w+) (\d+)-(?:(\w+) )?(\d+)", when)
    if m and m.group(1) in MONTHS:
        a, b = day(m.group(1), m.group(2)), day(m.group(3) or m.group(1), m.group(4))
        return int(a.timestamp()), int((b + pd.Timedelta(days=1)).timestamp())
    m = re.fullmatch(r"in (\w+)", when)
    if m and m.group(1) in MONTHS:
        a = pd.Timestamp(year=year, month=MONTHS[m.group(1)], day=1, tz=ET)
        return int(a.timestamp()), int((a + pd.offsets.MonthBegin(1)).timestamp())
    m = re.fullmatch(r"by (\w+) (\d+)(?:, (\d{4}))?", when)
    if m and m.group(1) in MONTHS:
        b = day(m.group(1), m.group(2), int(m.group(3) or year))
        return int(created.timestamp()), int((b + pd.Timedelta(days=1)).timestamp())
    return None


def klines(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """Binance spot candles of one day (1s) or month (1m): start (epoch s), high, low."""
    kind = "daily" if len(period) == 10 else "monthly"
    path = config.DATA / "binance" / f"{symbol}-{interval}-{period}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(f"https://data.binance.vision/data/spot/{kind}/klines/{symbol}/{interval}/{symbol}-{interval}-{period}.zip", timeout=300)
        if r.status_code == 404:
            return pd.DataFrame(columns=["t", "high", "low"])
        r.raise_for_status()
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=[0, 2, 3])
    unit = 10**6 if k[0].iloc[0] > 10**14 else 10**3
    return pd.DataFrame({"t": (k[0] // unit).to_numpy(np.int64), "high": k[2].to_numpy(float), "low": k[3].to_numpy(float)})


_minutes = {}


def minutes(symbol: str, a: int, b: int) -> pd.DataFrame:
    """One-minute candles covering [a, b): monthly files, plus daily files for the month not yet published."""
    out = []
    for month in pd.period_range(pd.Timestamp(a, unit="s"), pd.Timestamp(b, unit="s"), freq="M"):
        key = (symbol, str(month))
        if key not in _minutes:
            k = klines(symbol, "1m", str(month))
            if k.empty:
                days = pd.date_range(month.start_time, min(month.end_time, pd.Timestamp.now() - pd.Timedelta(days=1)), freq="D")
                k = pd.concat([klines(symbol, "1m", d.strftime("%Y-%m-%d")) for d in days] or [k])
            _minutes[key] = k
        out.append(_minutes[key])
    k = pd.concat(out)
    return k[(k.t >= a - 60) & (k.t < b)]


def touch(symbol: str, up: bool, level: float, a: int, b: int) -> int | None:
    """The end of the first second in [a, b) whose candle reached the level; None if none did."""
    m = minutes(symbol, a, b)
    m = m[m.t + 60 > a]
    hit = m[(m.high >= level) if up else (m.low <= level)]
    for t in hit.t.head(3):                                           # the minute; then the second inside it
        s = klines(symbol, "1s", pd.Timestamp(t, unit="s").strftime("%Y-%m-%d"))
        s = s[(s.t >= max(t, a)) & (s.t < t + 60)]
        s = s[(s.high >= level) if up else (s.low <= level)]
        if len(s):
            return int(s.t.iloc[0]) + 1
    return None


def run():
    M = pd.read_parquet(config.DATA / "markets.parquet")
    M = M[M.closed_at.notna() & (M.closed_at >= pd.Timestamp("2026-05-28", tz="UTC"))]
    P = M.assign(q=M.question.map(lambda s: Q.match(s or ""))).dropna(subset=["q"])
    done = {r["market_id"] for r in config.read_jsonl(OUT)}

    def gamma(mid):
        m = requests.get(f"https://gamma-api.polymarket.com/markets/{mid}", timeout=60).json()
        p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        return (p[0] > .5) if p and max(p) > .99 else None

    print("price-touch markets on BTC and ETH, closed:", len(P), "| to do:", int((~P.market_id.astype(str).isin(done)).sum()), flush=True)
    with config.open_jsonl(OUT) as out:
        for r in P.itertuples():
            if str(r.market_id) in done:
                continue
            asset, verb, num, k, when = r.q.groups()
            level, up = float(num.replace(",", "")) * (1000 if k else 1), verb == "reach"
            w = window(when, r.created_at)
            rec = {"market_id": str(r.market_id), "question": r.question, "asset": asset, "up": up, "level": level, "status": "window not read"}
            if w:
                a, b = max(w[0], int(r.created_at.timestamp())), min(w[1], int(r.closed_at.timestamp()))   # prints before the market existed do not count
                try:
                    yes, T = gamma(r.market_id), touch(SYMBOL[asset], up, level, a, b)
                    rec.update(yes_won=yes, T=T, status="no touch" if T is None else "touched")
                    if T is not None and yes:
                        pre = jumps.minute_prices(r.token_a, T - 600, T - 45)           # the displayed price a minute before the print
                        rec["price_before"] = float(pre.iloc[-1]) if len(pre) else None
                        if rec["price_before"] is not None and rec["price_before"] >= PRICED:
                            rec["status"] = "already priced"                                # nothing to take: the book is not read
                        else:
                            rows = ladder.ladder_take(r.token_a, float(r.fee_rate or 0), True, T, offsets=OFFSETS)
                            rec.update(status="ok" if rows else "no book", take={str(x["offset_s"]): {"best": x["best"], "spent": x["spent"], "profit": x["profit"]} for x in rows})
                except bookarchive.ArchiveAuthError as e:
                    print("stopped:", e)
                    return
                except requests.RequestException as e:
                    rec["status"] = f"error {type(e).__name__}"
            out.write(json.dumps(rec) + "\n")
            out.flush()
            t = rec.get("take", {})
            print(f"{r.question[:52]:52s} {rec['status']:16s} won {rec.get('yes_won')!s:5s} "
                  f"{pd.Timestamp(rec['T'], unit='s').strftime('%m-%d %H:%M:%S') if rec.get('T') else '':15s} ask -10s {t.get('-10', {}).get('best')} +1s {t.get('1', {}).get('best')} profit +1s {t.get('1', {}).get('profit', 0):8.0f}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    print("markets", len(R), R.status.value_counts().to_dict())
    print("resolved Yes with no touch found in the window:", int(((R.status == "no touch") & (R.yes_won == True)).sum()),  # noqa: E712
          "| touched but resolved No:", int(((R.status == "touched") & (R.yes_won == False)).sum()))                     # noqa: E712
    ok = R[R.status == "ok"].copy()
    rows = []
    for d in map(str, OFFSETS):
        p = np.array([t[d]["profit"] for t in ok["take"]])
        s = np.array([t[d]["spent"] for t in ok["take"]])
        best = pd.Series([t[d]["best"] for t in ok["take"]], dtype=float)
        rows.append({"seconds from the print": d, "markets with Yes at 99c or less": int((s > 0).sum()), "at 90c or less": int((best <= .90).sum()), "spent": s.sum(), "profit": p.sum(),
                     "over $100": int((p > 100).sum()), "over $1,000": int((p > 1000).sum()), "median when any": float(np.median(p[s > 0])) if (s > 0).any() else 0})
    print(f"\nbuy every Yes offer at 99c or less after the level printed on Binance ({len(ok)} markets that were touched and have a book):")
    print(pd.DataFrame(rows).round(0).to_string(index=False))
    for d in ("-10", "1", "10", "60"):
        ok[f"p{d}"] = [t[d]["profit"] for t in ok["take"]]
    ok["ask-10"], ok["ask1"] = [t["-10"]["best"] for t in ok["take"]], [t["1"]["best"] for t in ok["take"]]
    ok["when"] = pd.to_datetime(ok["T"], unit="s").dt.strftime("%m-%d %H:%M:%S")
    print("\nmost left 1 s after the print:")
    print(ok.nlargest(15, "p1")[["question", "when", "ask-10", "ask1", "p-10", "p1", "p10", "p60"]].assign(question=lambda d: d.question.str[:50]).round(2).to_string(index=False))
    ok["month"] = pd.to_datetime(ok["T"], unit="s").dt.strftime("%Y-%m")
    print("\nby month, profit 1 s after the print:")
    print(ok.groupby("month").agg(markets=("p1", "size"), profit=("p1", "sum"), over_100=("p1", lambda s: int((s > 100).sum()))).round(0).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
