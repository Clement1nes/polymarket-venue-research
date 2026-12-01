"""US 2026 midterm races on Polymarket, and the judgments that tie an X post to one race (scripts/election_night.py).

A post is tied to a race by the race's own facts, given to Jev in the state: the office and place and the two
candidates' names (Polymarket's groupItemTitle, e.g. "Zack Mullock (D)"). The first source-race pass gave Jev only
the market's question ("Will the Democratic Party win the NJ-02 House seat?") and it took any House result in the
same state for that district.
"""
import re

import pandas as pd

STATES = dict(zip(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split(),
    ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
     "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
     "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
     "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas",
     "Utah", "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming"]))
RACE = re.compile(r"^Will the (Democratic Party|Republican Party|Democrats|Republicans) win the "
                  r"(?:([A-Z]{2}-\d{2}) House seat|(.+?) (Senate|governor) race in 2026)\?$")


def parse(question: str) -> dict | None:
    """{'party': 'D'|'R', 'office': 'house'|'senate'|'governor', 'place': 'NJ-02'|'Florida'} for a party-wins-a-race market."""
    m = RACE.match(question or "")
    if not m:
        return None
    return {"party": m.group(1)[0], "office": "house" if m.group(2) else m.group(4).lower(), "place": m.group(2) or m.group(3)}


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def office_text(office: str, place: str) -> str:
    if office == "house":
        st, n = place.split("-")
        return f"U.S. House of Representatives, {place} ({STATES.get(st, st)}'s {ordinal(int(n))} congressional district)"
    return f"U.S. Senate, {place}" if office == "senate" else f"Governor of {place}"


def state_for(race: dict) -> dict:
    """What Jev is shown about the race. A party with no named candidate is described, not left blank."""
    name = lambda p, word: (race["markets"].get(p) or {}).get("name") or f"the {word} nominee"   # noqa: E731
    return {"office": office_text(race["office"], race["place"]), "election": "the general election of November 3, 2026",
            "democrat": name("D", "Democratic"), "republican": name("R", "Republican")}


def final_run(p: pd.Series, lo: float = 0.80, settled: float = 0.95) -> tuple | None:
    """p: the WINNER's Yes price by minute (epoch seconds), election night onward. (t_lo, t95): the last minute the
    price was at `lo` or less (0.90 if it never was), and the first minute of its final stay at `settled` or more.
    None if it was never at 0.90 or less (nothing to price) or was not settled by the end of the series."""
    below = p[p < settled]
    if below.empty or below.index[-1] == p.index[-1]:
        return None
    t95 = int(p.index[p.index.get_loc(below.index[-1]) + 1])
    for level in (lo, 0.90):
        low = p[(p <= level) & (p.index < t95)]
        if len(low):
            return int(low.index[-1]), t95
    return None


def query(race: dict) -> str:
    """X search terms for one race: both candidates' full names as phrases, plus the district in two spellings, or
    "<State> Senate" / "<State> governor"; and one of the words a result is reported with."""
    t = [f'"{m["name"]}"' for m in race["markets"].values() if m.get("name")]
    if race["office"] == "house":
        st, n = race["place"].split("-")
        t += [f'"{st}-{n}"', f'"{st}-{int(n)}"']
    else:
        t.append(f'"{race["place"]} {"Senate" if race["office"] == "senate" else "governor"}"')
    return "(" + " OR ".join(t) + ") (" + " OR ".join(WIN_WORDS) + ")"


# Amendment of 25 Nov (README): 150 races over 575 hours of windows cannot be searched post by post on the credit
# there is, so a post must also carry one of the words a result is reported with.
WIN_WORDS = ("wins win won winner victory called calls call projected projects projection defeats defeated beats elected "
             "reelected re-elected flips flipped holds concedes conceded declared").split()


# One Jev request per post. Each question is answered alone, so each names the race through the state's paths.
_WON = {"true": "It states as settled fact that this candidate won: a race call or projection for them, or that they win, "
                "defeat their opponent, are elected or re-elected, flip or hold the seat, or that the opponent conceded.",
        "false": "It does not: the candidate is only leading, favoured or predicted to win; it gives a forecast, a win "
                 "probability or partial vote counts; it cheers before a result; it reports a win in a different contest; "
                 "or it says the opponent won."}
QUESTIONS = {
    "about": ("Is `post.text` about the election described in `race`?", {
        "true": "The post concerns this specific contest: it names `race.democrat` or `race.republican` as a candidate in it, "
                "or names this office in this place.",
        "false": "The post is about a different contest, such as another district, another state, another office or other "
                 "candidates, even if it shares a party, a state or a surname with this one."}),
    "dem_won": ("Does `post.text` state that `race.democrat` has won the election described in `race`?", _WON),
    "rep_won": ("Does `post.text` state that `race.republican` has won the election described in `race`?", _WON),
    "desk": ("Does `post.text` give a news organisation's or decision desk's race call as the source of the result?", {
        "true": "It says an outlet such as AP, CNN, NBC, ABC, CBS, Fox News, the New York Times or Decision Desk HQ has called "
                "or projected the race, or `post.author` is such an outlet announcing its own call.",
        "false": "The result is the writer's own claim, or no source is given."}),
}


def call(a: dict, yes: float = 0.7, no: float = 0.3) -> int:
    """+1: the post says the Democrat won this race, -1: the Republican, 0: neither. Judgments from Jev, the rule here."""
    if a["about"] < yes:
        return 0
    if a["dem_won"] >= yes and a["rep_won"] <= no:
        return 1
    if a["rep_won"] >= yes and a["dem_won"] <= no:
        return -1
    return 0
