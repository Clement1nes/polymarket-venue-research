"""Turn simulated trades into the numbers the question needs, with honest error bars.

Posts about one story move one market together, so trades are not independent draws. Confidence intervals and
p-values resample whole clusters (a Polymarket event on a calendar day), not single trades.
"""
import numpy as np
import pandas as pd

KEYS = ["source", "latency_s", "horizon_s", "size_usd"]


def _cluster_boot(pnl: np.ndarray, cluster: np.ndarray, n_boot=5000, seed=7):
    """95% interval of the mean P&L per trade and a two-sided p-value for 'mean = 0', resampling clusters."""
    groups = [pnl[cluster == c] for c in pd.unique(cluster)]
    if len(groups) < 5:
        return np.nan, np.nan, np.nan  # too few independent stories for any interval to mean something
    rng = np.random.default_rng(seed)
    sums, counts = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), (n_boot, len(groups)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    centred = means - pnl.mean()
    return lo, hi, float((np.abs(centred) >= abs(pnl.mean())).mean())


def summarize(trades: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    out = []
    # a run in which nothing filled has none of the fill columns
    trades = trades.reindex(columns=trades.columns.union(["cost", "pnl_net", "pnl_gross", "fee_in", "fee_out", "unsold", "avg_px"], sort=False))
    for k, g in trades.groupby(keys):
        booked = g[~g.status.isin(["no_data", "no_book", "wide_spread"])]  # orders actually sent
        ok = g[g.status == "ok"].sort_values("t0")
        rec = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        rec.update(signals=len(g), no_data=int((g.status == "no_data").sum()), no_book=int((g.status == "no_book").sum()),
                   wide_spread=int((g.status == "wide_spread").sum()),
                   orders_filled=float((booked.status != "no_fill").mean()) if len(booked) else np.nan,
                   usd_filled=float(booked.cost.fillna(0).sum() / booked.size_usd.sum()) if len(booked) else np.nan,
                   exit_unknown=int((g.status == "no_exit_book").sum()), trades=len(ok))
        if len(ok):
            pnl = ok.pnl_net.to_numpy()
            day = ok.t0.dt.floor("D")
            daily = ok.groupby(day).pnl_net.sum().reindex(pd.date_range(day.min(), day.max()), fill_value=0.0)
            curve = np.cumsum(pnl)
            lo, hi, p = _cluster_boot(pnl, (ok.event_id.astype(str) + "|" + day.astype(str)).to_numpy())
            rec.update(net_pnl=pnl.sum(), mean_pnl=pnl.mean(), ci_lo=lo, ci_hi=hi, p_value=p,
                       ret_on_cost=pnl.sum() / ok.cost.sum(), win_rate=float((pnl > 0).mean()),
                       gross_pnl=ok.pnl_gross.sum(), fees=float((ok.fee_in + ok.fee_out).sum()),
                       # annualised from daily P&L; with under ~30 days this is a rough number, not an estimate to quote
                       sharpe=float(daily.mean() / daily.std() * np.sqrt(365)) if len(daily) > 2 and daily.std() > 0 else np.nan,
                       max_drawdown=float((np.maximum.accumulate(np.maximum(curve, 0)) - curve).max()),
                       clusters=ok.event_id.nunique(), days=len(daily), unsold_usd=float((ok.unsold * ok.avg_px).sum()))
        out.append(rec)
    return pd.DataFrame(out)


def p_vs_random(signal_pnl: np.ndarray, random_pnl: np.ndarray, n_draw=10000, seed=7) -> float:
    """Chance that as many random-time trades in the same markets average at least as well as the signal's trades."""
    if len(signal_pnl) == 0 or len(random_pnl) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(random_pnl, (n_draw, len(signal_pnl))).mean(1)
    return float((draws >= signal_pnl.mean()).mean())
