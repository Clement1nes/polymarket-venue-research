"""Write a plain-text report of one simulation run. Numbers only; reading them is the README's job."""
import pandas as pd

from . import config, stats

P = config.PRIMARY


def _tbl(df: pd.DataFrame) -> str:
    return "```\n" + df.to_string(index=False, float_format=lambda x: f"{x:,.4g}") + "\n```\n"


def write(trades: pd.DataFrame, name: str, note: str = "") -> str:
    s = stats.summarize(trades)
    prim = s[(s.latency_s == P["latency_s"]) & (s.horizon_s == P["horizon_s"]) & (s.size_usd == P["size_usd"])]
    at_size = s[s.size_usd == P["size_usd"]]
    cols = [c for c in ["source", "signals", "no_data", "no_book", "wide_spread", "orders_filled", "usd_filled", "exit_unknown", "trades",
                        "clusters", "days", "net_pnl", "mean_pnl", "ci_lo", "ci_hi", "p_value", "ret_on_cost", "win_rate",
                        "fees", "sharpe", "max_drawdown", "unsold_usd"] if c in s.columns]
    out = [f"# {name}\n", note, f"\nGenerated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC. Sizes in USD, P&L net of "
           "taker fees on both legs, fills only against recorded book levels.\n",
           f"## Primary test: {P['latency_s']} s latency, {P['horizon_s']} s hold, ${P['size_usd']} orders\n", _tbl(prim[cols])]

    for src in s.source.unique():
        ok = trades[(trades.source == src) & (trades.status == "ok") & (trades.latency_s == P["latency_s"])
                    & (trades.horizon_s == P["horizon_s"]) & (trades.size_usd == P["size_usd"])]
        rnd = trades[(trades.source == f"random~{src}") & (trades.status == "ok") & (trades.latency_s == P["latency_s"])
                     & (trades.horizon_s == P["horizon_s"]) & (trades.size_usd == P["size_usd"])]
        if len(rnd):
            out.append(f"`{src}` vs random entries in the same markets: mean {ok.pnl_net.mean():.3f} vs "
                       f"{rnd.pnl_net.mean():.3f} per trade; chance random does as well: "
                       f"{stats.p_vs_random(ok.pnl_net.to_numpy(), rnd.pnl_net.to_numpy()):.3f}\n")

    if "mean_pnl" in s.columns:
        for metric, label in (("mean_pnl", "Mean net P&L per trade"), ("ret_on_cost", "Net return on money deployed"),
                              ("win_rate", "Win rate"), ("usd_filled", "Share of requested dollars filled"),
                              ("trades", "Completed trades")):
            out += [f"## {label} by latency and hold (${P['size_usd']} orders)\n",
                    _tbl(at_size.pivot_table(index=["source", "latency_s"], columns="horizon_s", values=metric).reset_index())]
        cap = s[(s.latency_s == P["latency_s"]) & (s.horizon_s == P["horizon_s"])]
        out += [f"## Capacity: order size at {P['latency_s']} s latency, {P['horizon_s']} s hold\n",
                _tbl(cap[["source", "size_usd", "trades", "usd_filled", "net_pnl", "mean_pnl", "ret_on_cost", "unsold_usd"]])]
        cat = stats.summarize(trades[(trades.latency_s == P["latency_s"]) & (trades.horizon_s == P["horizon_s"])
                                     & (trades.size_usd == P["size_usd"])], keys=["source", "fee_type"])
        out += ["## By market category (primary settings)\n",
                _tbl(cat[[c for c in ["source", "fee_type", "signals", "trades", "net_pnl", "mean_pnl", "ret_on_cost", "win_rate"] if c in cat.columns]])]
        # the token's mid price at post time (known before the order is sent): a 1-tick spread is 0.2% of a 50c token
        # and 50% of a 0.2c one, so costs only mean something per price band
        pt = trades[(trades.latency_s == P["latency_s"]) & (trades.horizon_s == P["horizon_s"]) & (trades.size_usd == P["size_usd"])]
        band = pd.cut(pt.mid_t0, [0, .05, .2, .8, .95, 1], labels=["a <5c", "b 5-20c", "c 20-80c", "d 80-95c", "e >95c"])
        bands = stats.summarize(pt.assign(price_band=band.astype(object).fillna("one-sided book")), keys=["source", "price_band"])
        out += ["## By the token's price at post time (primary settings)\n",
                _tbl(bands[[c for c in ["source", "price_band", "signals", "trades", "clusters", "usd_filled", "mean_pnl", "ret_on_cost", "win_rate", "unsold_usd"] if c in bands.columns]])]

    one = trades[(trades.latency_s == config.LATENCIES_S[0]) & (trades.size_usd == config.SIZES_USD[0])]
    move = one.groupby(["source", "horizon_s"]).mid_move.agg(["count", "mean", "median"]).reset_index()
    out += ["## Mid-price move of the bought token after the post (measurement only; never used as a fill price)\n", _tbl(move)]
    out += ["## Order outcomes\n", _tbl(trades.groupby(["source", "status"]).size().rename("rows").reset_index())]

    path = config.ROOT / "reports" / f"{name}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)
