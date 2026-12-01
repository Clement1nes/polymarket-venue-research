"""A free first look, before paying for L2 data: did the market's displayed price move after a signal's post?

Uses Polymarket's public 1-minute price history. This is NOT a backtest and produces no P&L: the displayed price is a
midpoint or last trade, not a price anyone could trade at, and one-minute bars cannot resolve the first 30 seconds.
It answers one thing: is there any price reaction to chase at all, and had it already happened before the post?
"""
import numpy as np
import pandas as pd
import requests

from . import config, signals

URL = "https://clob.polymarket.com/prices-history"
HORIZONS = (300, 1800, 3600)


def _day_prices(token: str, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    start, end = int(day.timestamp()) - 3600, int(day.timestamp()) + 86400 + 7200
    r = requests.get(URL, params={"market": token, "startTs": start, "endTs": end, "fidelity": 1}, timeout=60)
    r.raise_for_status()
    # the endpoint appends today's price after the requested window: drop it, it is the future
    h = [(x["t"], x["p"]) for x in r.json().get("history", []) if x["t"] <= end]
    return np.array([t for t, _ in h]), np.array([p for _, p in h])


def run(name: str, random_per_signal: int = 20) -> str:
    sig = pd.read_parquet(config.DATA / f"signals_{name}.parquet")
    both = pd.concat([sig, signals.random_signals(sig, random_per_signal)], ignore_index=True)
    cache, rows = {}, []
    for s in both.itertuples():
        k = (s.token, s.t0.floor("D"))
        if k not in cache:
            cache[k] = _day_prices(*k)
        ts, px = cache[k]
        t0 = s.t0.timestamp()

        def at(t):  # last displayed price at or before t, if one was printed in the 10 minutes before
            i = np.searchsorted(ts, t, side="right") - 1
            return px[i] if i >= 0 and t - ts[i] <= 600 else np.nan

        rows.append({"source": s.source, "market_id": s.market_id, "p0": at(t0), "pre_300": at(t0) - at(t0 - 300),
                     **{f"post_{h}": at(t0 + h) - at(t0) for h in HORIZONS}})
    d = pd.DataFrame(rows)
    out = [f"# Price check: {name}\n",
           "Displayed price of the token the signal would buy, 1-minute bars, Polymarket public API. Positive = moved the "
           "signal's way. **Not executable prices; no P&L can be read from this.** `pre_300` is the move in the five "
           "minutes BEFORE the post: a large value there means the market had the news first.\n"]
    for col in ["pre_300"] + [f"post_{h}" for h in HORIZONS]:
        g = d.dropna(subset=[col]).groupby("source")[col]
        t = pd.DataFrame({"n": g.size(), "mean": g.mean(), "median": g.median(),
                          "moved_2c_for": g.apply(lambda x: (x >= 0.02).mean()),
                          "moved_2c_against": g.apply(lambda x: (x <= -0.02).mean())}).reset_index()
        out += [f"## {col}\n", "```\n" + t.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n"]
    out.append(f"Signals with no displayed price at post time: {int(d.p0.isna().sum())} of {len(d)}.\n")
    path = config.ROOT / "reports" / f"pricecheck_{name}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    d.to_parquet(config.DATA / f"pricecheck_{name}.parquet")
    return str(path)
