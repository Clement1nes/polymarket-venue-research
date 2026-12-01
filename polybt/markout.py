"""Who earns the spread? Markouts of every recorded trade, from the side of the resting order it hit.

Every test so far had us TAKE liquidity and lose the spread plus fees. This measures the other side. For each trade
on the tape (the archive `trades`: time, price, size, and whether the taker bought or sold):
  effective spread   what the taker paid against the mid just before the trade
  markout at h       what the maker is up h seconds later, valued at the mid then: for a taker buy at P, P - mid(t+h)
A maker's markout is the spread it captured minus how far the price then moved against it (adverse selection). If
the average stays above zero, resting orders are paid for providing liquidity; if it goes below, the takers know
more than the makers. Makers pay no fee and receive a rebate (a share of the taker fee), added separately.

This is a measurement of all makers together, not a backtest of one: it says whether the edge exists on that side,
not how much of the flow a newcomer at the back of the queue would get (and the back of the queue is hit
disproportionately by the trades that move the price). The mid needs a two-sided book; trades without one are left out.
"""
import numpy as np
import pandas as pd

from . import book, config, bookarchive

HORIZONS_S = (10, 60, 300, 3600)


def token_day(token: str, day: str) -> pd.DataFrame:
    """One row per trade: side (+1 taker bought), price, shares, mid before, mid at each horizon."""
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    path = bookarchive.fetch("trades", day, token)
    paths = bookarchive.l2_paths(token, t0, t0 + 86400 * 10**6 - 1)
    if path is None or not paths:
        return pd.DataFrame()
    try:
        tr = pd.read_csv(path, usecols=["timestamp", "side", "price", "amount"])
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    l2 = book.load_l2(paths)
    if not len(tr) or not l2:
        return pd.DataFrame()
    tr = tr.sort_values("timestamp")
    ts = tr.timestamp.to_numpy()
    queries = sorted({int(q) for q in np.concatenate([ts - 1] + [ts + h * 10**6 for h in HORIZONS_S])})
    # keep one number per query, not the ladder: a busy token has tens of thousands of trades
    mid_of = lambda bids, asks: (max(bids) + min(asks)) / 2 / book.SCALE if bids and asks else np.nan
    state = dict(zip(queries, book.book_states(l2, queries, view=mid_of)))
    mid = lambda q: (lambda v: np.nan if v is None else v)(state[int(q)])
    out = pd.DataFrame({"token": token, "t": pd.to_datetime(ts, unit="us", utc=True), "side": np.where(tr.side == "buy", 1, -1),
                        "price": tr.price.to_numpy(), "shares": tr.amount.to_numpy(), "mid_pre": [mid(q - 1) for q in ts]})
    for h in HORIZONS_S:
        out[f"mid_{h}"] = [mid(q + h * 10**6) for q in ts]
    return out


def summarize(tr: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Dollar-weighted, in cents per share: the spread takers paid and what makers kept at each horizon."""
    d = tr.dropna(subset=["mid_pre"]).copy()
    d["usd"] = d.price * d.shares
    d["eff"] = d.side * (d.price - d.mid_pre)
    rows = []
    for k, g in d.groupby(by):
        rec = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        rec.update(trades=len(g), tokens=g.token.nunique(), usd=g.usd.sum(), avg_price=np.average(g.price, weights=g.shares),
                   eff_spread_c=100 * np.average(g.eff, weights=g.shares))
        for h in HORIZONS_S:
            ok = g.dropna(subset=[f"mid_{h}"])
            m = ok.side * (ok.price - ok[f"mid_{h}"])
            rec[f"markout_{h}s_c"] = 100 * np.average(m, weights=ok.shares) if len(ok) else np.nan
            if h == 300 and len(ok):
                # per-token means, so one busy market cannot fake significance: is the 5-min markout above zero?
                per = (m * ok.shares).groupby(ok.token).sum() / ok.shares.groupby(ok.token).sum()
                rec["tokens_positive_300s"] = float((per > 0).mean())
                rec["t_300s"] = float(per.mean() / (per.std() / np.sqrt(len(per)))) if len(per) > 2 and per.std() > 0 else np.nan
        # the taker fee per share, of which makers receive rebate_rate; a maker pays nothing
        rec["taker_fee_c"] = 100 * np.average(g.fee_rate * g.price * (1 - g.price), weights=g.shares)
        rec["maker_rebate_c"] = 100 * np.average(g.rebate_rate * g.fee_rate * g.price * (1 - g.price), weights=g.shares)
        rows.append(rec)
    return pd.DataFrame(rows)


def run(tokens: pd.DataFrame, days: list[str], name: str, note: str = "") -> str:
    """tokens: token, fee_type, fee_rate, rebate_rate, question. Writes reports/markout_<name>.md."""
    parts = []
    for day in days:
        for r in tokens.itertuples():
            d = token_day(r.token, day)
            if len(d):
                parts.append(d.assign(fee_type=r.fee_type, fee_rate=r.fee_rate, rebate_rate=r.rebate_rate, day=day))
    tr = pd.concat(parts, ignore_index=True)
    tr["band"] = pd.cut(tr.price, [0, .05, .2, .8, .95, 1], labels=["a <5c", "b 5-20c", "c 20-80c", "d 80-95c", "e >95c"]).astype(str)
    tr["size"] = pd.cut(tr.price * tr.shares, [0, 20, 200, 2000, 1e12], labels=["a <$20", "b $20-200", "c $200-2k", "d $2k+"]).astype(str)
    tr.to_parquet(config.DATA / f"markout_{name}.parquet")
    fmt = lambda d: "```\n" + d.to_string(index=False, float_format=lambda v: f"{v:,.3f}") + "\n```\n"
    out = [f"# Maker markouts: {name}\n", note,
           f"\n{len(tr):,} trades on {tr.token.nunique()} tokens, ${(tr.price * tr.shares).sum():,.0f} traded; "
           f"{int(tr.mid_pre.isna().sum()):,} had no two-sided book just before and are left out.\n",
           "Cents per share, dollar-weighted. `eff_spread_c`: what takers paid over the mid. `markout_Ns_c`: what the "
           "resting side is up N seconds later (positive = makers kept it). `tokens_positive_300s` and `t_300s` treat "
           "each token as one observation. Add `maker_rebate_c` to a markout for a maker's take; takers also paid `taker_fee_c`.\n",
           "## By category\n", fmt(summarize(tr, ["fee_type"])), "## By price of the token\n", fmt(summarize(tr, ["band"])),
           "## By trade size\n", fmt(summarize(tr, ["size"])), "## By day\n", fmt(summarize(tr, ["day"]))]
    path = config.ROOT / "reports" / f"markout_{name}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
