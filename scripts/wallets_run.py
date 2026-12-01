"""python scripts/wallets_run.py rank | follow   (see polybt/wallets.py). Resumable; run from the project root."""
import sys

import pandas as pd

from polybt import config, wallets

CUTOFF = pd.Timestamp("2026-10-25", tz="UTC")
a = pd.read_parquet(config.DATA / "other_all_2026-10-02_2026-10-25.parquet")
a = a[a.closed_at < CUTOFF]                         # everything used for ranking is known by the cutoff
if sys.argv[1] == "rank":
    rank = wallets.aggregate(a, "rank")
    rank.to_parquet(config.DATA / "wallet_rank.parquet")
    g = wallets.groups(rank)
    g.to_parquet(config.DATA / "wallet_groups.parquet")
    print("wallets", len(rank), "| eligible", len(g), "| buys", int(rank.buys.sum()), "| spent $", round(rank.cost.sum()))
    print(g.groupby("group").agg(n=("wallet", "size"), cost=("cost", "sum"), pnl=("pnl", "sum"), med_score=("score", "median"),
                                 med_events=("events", "median")).round(2).to_string())
if sys.argv[1] == "follow":
    b = pd.read_parquet(config.DATA / "other_all_2026-10-25_2026-11-17.parquet")
    b = b[b.closed_at >= CUTOFF]
    g = pd.read_parquet(config.DATA / "wallet_groups.parquet")
    later = wallets.aggregate(b, "follow", since=int(CUTOFF.timestamp()), keep=set(g[g.group != "other"].wallet))
    later.to_parquet(config.DATA / "wallet_later.parquet")
    m = g.merge(later, on="wallet", how="left", suffixes=("", "_later")).fillna({"cost_later": 0, "pnl_later": 0, "buys_later": 0})
    m.to_parquet(config.DATA / "wallet_persistence.parquet")
    print("follow-period wallets", len(later), "| buys", int(later.buys.sum()), "| spent $", round(later.cost.sum()), "| pnl $", round(later.pnl.sum()))
    t = m.groupby("group").agg(wallets=("wallet", "size"), active_later=("buys_later", lambda s: int((s > 0).sum())), cost=("cost", "sum"),
                               pnl=("pnl", "sum"), cost_later=("cost_later", "sum"), pnl_later=("pnl_later", "sum"))
    t["roi"], t["roi_later"] = t.pnl / t.cost, t.pnl_later / t.cost_later
    t["in_profit_later"] = m[m.cost_later > 0].groupby("group").apply(lambda x: (x.pnl_later > 0).mean(), include_groups=False)
    print(t.round(3).to_string())
    act = m[m.cost_later >= 500]
    print("eligible wallets with $500+ spent later:", len(act), "| rank correlation of ranking score with later ROI:",
          round(act.score.corr(act.pnl_later / act.cost_later, method="spearman"), 3),
          "| with later score:", round(act.score.corr(act.score_later, method="spearman"), 3))
if sys.argv[1] == "copy":
    # Copying on a random 600 token-days a group (47,000 token-days in all is more book files than this machine can pull).
    import json
    b = pd.read_parquet(config.DATA / "other_all_2026-10-25_2026-11-17.parquet")
    fees = dict(zip(b.market_id, b.fee_rate))
    g = pd.read_parquet(config.DATA / "wallet_groups.parquet")[["wallet", "group"]]
    buys = pd.DataFrame(config.read_jsonl(config.DATA / "wallet_buys_follow.jsonl")).drop_duplicates().merge(g, on="wallet")
    buys["day"] = pd.to_datetime(buys.ts, unit="s").dt.strftime("%Y-%m-%d")
    buys = buys[buys.day <= "2026-11-16"]                       # the archive publishes a day's books the day after
    td = buys.drop_duplicates(["group", "token", "day"])[["group", "token", "day"]]
    pick = pd.concat([x.sample(min(600, len(x)), random_state=7) for _, x in td.groupby("group")])
    path = config.DATA / "wallet_copies.jsonl"
    done = {(r["group"], r["token"], r["day"]) for r in config.read_jsonl(path) if "day" in r}
    with config.open_jsonl(path) as out:
        for p in pick.itertuples():
            if (p.group, p.token, p.day) in done:
                continue
            rows = wallets.follow(buys[(buys.group == p.group) & (buys.token == p.token) & (buys.day == p.day)], fees)
            out.write(json.dumps({"group": p.group, "token": p.token, "day": p.day, "rows": rows.to_dict("records")}) + "\n")
            out.flush()
    recs = [r for r in config.read_jsonl(path) if "rows" in r]
    print("token-days done", len(recs), "of", len(pick))
if sys.argv[1] == "fade":
    # Pre-registered (README): the other side of each group's buys, on events the copying sample never touched.
    import json
    b = pd.read_parquet(config.DATA / "other_all_2026-10-25_2026-11-17.parquet")
    fees = dict(zip(b.market_id, b.fee_rate))
    g = pd.read_parquet(config.DATA / "wallet_groups.parquet")[["wallet", "group"]]
    buys = pd.DataFrame(config.read_jsonl(config.DATA / "wallet_buys_follow.jsonl")).drop_duplicates().merge(g, on="wallet")
    buys["day"] = pd.to_datetime(buys.ts, unit="s").dt.strftime("%Y-%m-%d")
    buys = buys[buys.day <= "2026-11-16"]
    seen = {x["event_id"] for r in config.read_jsonl(config.DATA / "wallet_copies.jsonl") if "rows" in r for x in r["rows"]}
    td = buys[~buys.event_id.isin(seen)].drop_duplicates(["group", "token", "day"])[["group", "token", "day"]]
    pick = pd.concat([x.sample(min(600, len(x)), random_state=11) for _, x in td.groupby("group")])
    path = config.DATA / "wallet_fades.jsonl"
    done = {(r["group"], r["token"], r["day"]) for r in config.read_jsonl(path) if "day" in r}
    with config.open_jsonl(path) as out:
        for p in pick.itertuples():
            if (p.group, p.token, p.day) in done:
                continue
            rows = wallets.follow(buys[(buys.group == p.group) & (buys.token == p.token) & (buys.day == p.day)], fees)
            out.write(json.dumps({"group": p.group, "token": p.token, "day": p.day, "rows": rows.to_dict("records")}) + "\n")
            out.flush()
    print("events excluded", len(seen), "| token-days done", len([r for r in config.read_jsonl(path) if "rows" in r]), "of", len(pick))
