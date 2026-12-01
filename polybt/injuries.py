"""Sports injuries and team news from beat reporters, traded on the team's next game (README, test 3).

Jev makes the judgments in two steps; the decision is code:
  1. for every team of the reporter's league: is the post about that team or one of its players?
  2. for a team it is about: has something just happened? does it make the team less likely to win its next game?
     more likely?
  about >= 0.7, just happened >= 0.7, one direction >= 0.7 and the other <= 0.3  ->  bet against the team on bad
  news, on it on good news, in the game-winner market of its next game.
"""
import pandas as pd

from . import config

VERSION = "injuries/v1"
LATS = (1.5, 3.5, 6, 30)        # 0.5 s to see and send + the venue's 1 s or 3 s hold on sports orders; then slower
NAMES = {"nba": "NBA", "nfl": "NFL"}


def about_question(league: str, team: str):
    return (f"Is `post.text` about the {NAMES[league]} team the {team}, or about one of their players, coaches or staff?", {
        "true": f"The post reports news that concerns the {team} or a person currently with the {team}.",
        "false": "The post is about another team or person, or names this team only in passing, for example as an opponent or a former team."})


def team_questions(league: str, team: str) -> dict:
    t = f"the {NAMES[league]} team the {team}"
    return {
        "hurts": (f"Does `post.text` report something that makes {t} less likely to win their next game?", {
            "true": "A player of theirs is ruled out, injured, suspended, benched, traded away or unlikely to play in the next game.",
            "false": "Nothing in it weakens the team for its next game: good news, neutral news, contract or front-office business, or a matter for later in the season."}),
        "helps": (f"Does `post.text` report something that makes {t} more likely to win their next game?", {
            "true": "A player of theirs is cleared to play, returning from injury, activated, or newly acquired and available for the next game.",
            "false": "Nothing in it strengthens the team for its next game: bad news, neutral news, contract or front-office business, or a matter for later in the season."}),
    }


def bet(a: dict) -> int:
    """+1 bet on the team, -1 bet against it, 0 nothing. a: about, new_event, hurts, helps."""
    yes, no = config.NOUL_YES, config.NOUL_NO
    if a["about"] < yes or a["new_event"] < yes:
        return 0
    if a["hurts"] >= yes and a["helps"] <= no:
        return -1
    if a["helps"] >= yes and a["hurts"] <= no:
        return 1
    return 0


def games(universe: pd.DataFrame) -> pd.DataFrame:
    """The NBA and NFL game-winner markets of the project's list, with league and game date from the slug."""
    s = universe[universe.fee_type.fillna("").str.startswith("sports")]
    s = s.assign(league=s.slug.str.split("-").str[0], date=pd.to_datetime(s.slug.str.extract(r"(20\d{2}-\d\d-\d\d)")[0], format="%Y-%m-%d", errors="coerce"))
    return s[s.league.isin(NAMES) & s.question.str.contains(r" vs\.? ") & ~s.question.str.contains("O/U|Spread|:") & s.date.notna()]


def next_game(g: pd.DataFrame, league: str, team: str, t: pd.Timestamp):
    """The team's next game-winner market as seen at `t`: listed, not closed, game date on or after the post's US
    Eastern date; the earliest such. Returns (row, +1 if the team is the market's first outcome else -1) or None."""
    us_date = (t - pd.Timedelta(hours=5)).tz_localize(None).normalize()
    c = g[(g.league == league) & ((g.outcome_a == team) | (g.outcome_b == team)) & (g.date >= us_date) & (g.created_at < t)
          & (g.closed_at.isna() | (g.closed_at > t))].sort_values("date")
    if not len(c):
        return None
    row = c.iloc[0]
    return row, (1 if row.outcome_a == team else -1)
