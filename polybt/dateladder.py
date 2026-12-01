"""Arbitrage across the deadlines of one question.

"Putin out by December 31" can never be less likely than "Putin out by November 30". So Yes on the later deadline
plus No on the earlier one pays at least $1 (and $2 if it happens in between). For "... continues through <date>"
it is the other way round: the earlier date is the easier one. A pair of offers under $1 after fees is an
arbitrage, as in arb.ladder_bundle. What this takes on trust: that the markets of a group differ only in the date
(same rules otherwise).
"""
import re

import pandas as pd

MON = "January|February|March|April|May|June|July|August|September|October|November|December"
PAT = re.compile(rf"\b(by|before|through)\s+((?:end of\s+)?(?:(?:{MON})\s+\d{{1,2}}(?:,\s*\d{{4}})?|(?:{MON})(?:\s+\d{{4}})?|\d{{4}}))", re.I)


def deadline(question: str, year: int = 2026):
    """(question with the date blanked, 'by' or 'through', the deadline) or None. A date without a year is taken in
    `year` from October on and in the next year before that (the markets were alive in November 2026)."""
    m = PAT.search(question)
    if not m:
        return None
    word, text = m.group(1).lower(), re.sub(r"(?i)end of\s+", "", m.group(2))
    try:
        if re.fullmatch(r"\d{4}", text):
            when = pd.Timestamp(f"{text}-12-31")
        elif re.search(r"\d{4}", text):
            when = pd.Timestamp(text) if re.search(r"\d{1,2},", text) else pd.Timestamp(text) + pd.offsets.MonthEnd(0)
        else:
            when = pd.Timestamp(f"{text} {year}") if re.search(r"\d", text) else pd.Timestamp(f"{text} 1 {year}") + pd.offsets.MonthEnd(0)
            if when.month < 10:
                when += pd.DateOffset(years=1)
    except ValueError:
        return None
    return PAT.sub(lambda x: x.group(1) + " #", question, count=1), "through" if word == "through" else "by", when


def groups(markets: pd.DataFrame) -> pd.DataFrame:
    """Markets of one event whose questions differ only in the deadline, two or more distinct deadlines. Adds `group`,
    `word`, `when`, and `rank`: 0 for the EASIEST deadline of its group (latest for 'by', earliest for 'through')."""
    d = markets.assign(parsed=markets.question.map(deadline)).dropna(subset=["parsed"])
    d = d.assign(group=d.event_id.astype(str) + "|" + d.parsed.str[0], word=d.parsed.str[1], when=pd.to_datetime(d.parsed.str[2])).drop(columns="parsed")
    d = d.drop_duplicates(["group", "when"])
    d = d[d.groupby("group").when.transform("nunique") >= 2].copy()
    d["rank"] = d.groupby("group").when.rank(method="first", ascending=False).where(d.word == "by", d.groupby("group").when.rank(method="first")) - 1
    return d.sort_values(["group", "rank"])
