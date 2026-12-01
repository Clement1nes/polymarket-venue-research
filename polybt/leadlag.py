"""Related markets: does one lead the other, and do their prices ever contradict each other?

Pairs: the same person in "win the 2028 <party> presidential nomination" and "win the 2028 US Presidential
Election". Two tests on recorded books, second by second:

  CONTRADICTION  nobody wins the presidency without ... in practice, the nomination (an independent run is the
                 risk this ignores). So nomination Yes + presidency No pays at least $1, and a pair of offers under
                 $1 after fees is an arbitrage (arb.ladder_bundle, traded with latency as elsewhere).
  LEAD-LAG       when one market's mid moves MOVE or more within WINDOW_S seconds, buy the other in the same
                 direction `latency` seconds later at its offer, and sell it at the bid HOLD_S later. Fees on both
                 legs. One trade a pair and direction every COOLDOWN_S.
Rules fixed before any P&L was seen (2026-11-17).
"""
import re

import numpy as np
import pandas as pd

from . import arb, config

MOVE, WINDOW_S, HOLDS_S, LATENCIES_S, COOLDOWN_S, USD = 0.01, 10, (300, 3600), (1, 3, 6), 600, 100.0


def pairs(markets: pd.DataFrame) -> pd.DataFrame:
    """markets: market_id, question, token_a (Yes), fee_rate. One row per person with both a nomination and a
    presidency market."""
    name = lambda q, pat: (m := re.match(pat, q)) and re.sub(r"[^a-z]", "", m.group(1).lower())
    nom = markets.assign(who=markets.question.map(lambda q: name(q, r"Will (.+?) win the 2028 (?:Democratic|Republican) presidential nomination")))
    pres = markets.assign(who=markets.question.map(lambda q: name(q, r"Will (.+?) win the 2028 US Presidential Election")))
    return nom.dropna(subset=["who"]).merge(pres.dropna(subset=["who"]), on="who", suffixes=("_nom", "_pres"))


def lead_lag_trades(lead: np.ndarray, lag: np.ndarray, fee_rate: float) -> list[dict]:
    """lead, lag: 4 x seconds tops (ask, ask size, bid, bid size). Trades in `lag` triggered by moves in `lead`."""
    mid = (lead[0] + lead[2]) / 2
    move = mid[WINDOW_S:] - mid[:-WINDOW_S]                      # change over the last WINDOW_S seconds, known at its end
    out, next_ok = [], {+1: 0, -1: 0}
    fee = lambda p: fee_rate * p * (1 - p)
    for k in np.flatnonzero(np.abs(move) >= MOVE - 1e-9):
        i, d = k + WINDOW_S, int(np.sign(move[k]))
        if i < next_ok[d]:
            continue
        next_ok[d] = i + COOLDOWN_S
        for L in LATENCIES_S:
            j = i + L
            if j >= lag.shape[1]:
                continue
            px, size = (lag[0, j], lag[1, j]) if d > 0 else (1 - lag[2, j], lag[3, j])    # buy Yes, or No at 1 - bid
            if not (px == px and size > 0 and lag[0, j] - lag[2, j] <= config.MAX_SPREAD):
                continue
            shares = min(size, USD / px)
            rec = {"second": int(i), "direction": d, "latency_s": L, "move": float(move[k]), "px": float(px), "spent": float(shares * (px + fee(px)))}
            for H in HOLDS_S:
                e = j + H
                ex = (lag[2, e] if d > 0 else 1 - lag[0, e]) if e < lag.shape[1] else np.nan
                rec[f"pnl_{H}s"] = float(shares * (ex - fee(ex)) - rec["spent"]) if ex == ex else np.nan
            out.append(rec)
    return out


def run(p: pd.DataFrame, days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lead-lag trades, contradiction episodes) for every pair and day."""
    trades, eps = [], []
    for day in days:
        t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
        grid = np.arange(t0, t0 + 86400 * 10**6, 10**6)
        for r in p.itertuples():
            nom, pres = arb.tops(r.token_a_nom, grid), arb.tops(r.token_a_pres, grid)
            if nom is None or pres is None:
                continue
            for leader, lead, lag, rate in (("nomination", nom, pres, r.fee_rate_pres), ("presidency", pres, nom, r.fee_rate_nom)):
                trades += [{"who": r.who, "day": day, "leader": leader, **t} for t in lead_lag_trades(lead, lag, rate)]
            rate = np.array([r.fee_rate_nom, r.fee_rate_pres])
            b, r2 = arb.ladder_bundle(np.stack([nom, pres]), rate, 0, 1)        # nomination Yes + presidency No
            eps += [{"who": r.who, "day": day, **e} for e in arb.episodes(b, r2)]
    return pd.DataFrame(trades), pd.DataFrame(eps)
