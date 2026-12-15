"""Normalising raw Football-Data rows into one canonical match schema.

Canonical columns (one row = one match):

    match_id, league, country, season, date, time, kickoff,
    home_team, away_team, played,
    home_goals, away_goals, result,
    home_shots, away_shots, home_sot, away_sot, home_fouls, away_fouls,
    home_corners, away_corners, home_yellows, away_yellows,
    home_reds, away_reds,
    odds_home, odds_draw, odds_away, odds_over25, odds_under25,
    odds_ah_line, odds_ah_home, odds_ah_away

Odds are real Bet365 prices (Football-Data columns ``B365*``). They are kept
as market information only and never enter the feature matrix unless
``config.USE_ODDS_FEATURES`` is switched on.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from .. import config
from ..leagues import get_league, league_country

log = logging.getLogger(__name__)

STAT_COLUMNS = {
    "FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result",
    "HS": "home_shots", "AS": "away_shots",
    "HST": "home_sot", "AST": "away_sot",
    "HF": "home_fouls", "AF": "away_fouls",
    "HC": "home_corners", "AC": "away_corners",
    "HY": "home_yellows", "AY": "away_yellows",
    "HR": "home_reds", "AR": "away_reds",
}

# Real prices of one bookmaker (Bet365) so that every stored price is a
# price a bettor could actually take; no averages, no derived values.
ODDS_BOOKMAKER = "Bet365"
ODDS_SOURCES = {
    "odds_home": ["B365H"],
    "odds_draw": ["B365D"],
    "odds_away": ["B365A"],
    "odds_over25": ["B365>2.5"],
    "odds_under25": ["B365<2.5"],
    "odds_ah_home": ["B365AHH"],
    "odds_ah_away": ["B365AHA"],
}
AH_LINE_SOURCES = ["AHh", "BbAHh"]

NUMERIC_COLUMNS = [c for c in STAT_COLUMNS.values() if c != "result"] + list(ODDS_SOURCES) + ["odds_ah_line"]

CANONICAL_COLUMNS = [
    "match_id", "league", "country", "season", "date", "time", "kickoff",
    "home_team", "away_team", "played", "result", *NUMERIC_COLUMNS,
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def make_match_id(league: str, day: pd.Timestamp, home: str, away: str) -> str:
    """Stable identity of a match: league + date + home team + away team.

    Kick-off time is deliberately not part of the id: Football-Data
    fixtures and results sometimes disagree on the time of the same
    match, and a club never plays two league matches on one day.
    """
    return f"{league}-{day:%Y%m%d}-{slug(home)}-{slug(away)}"


def _pick_first(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for col in candidates:
        if col in df.columns:
            out = out.fillna(pd.to_numeric(df[col], errors="coerce"))
    return out


def _parse_dates(values: pd.Series) -> pd.Series:
    # Football-Data uses dd/mm/yy in older files and dd/mm/yyyy in newer.
    parsed = pd.to_datetime(values, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(values, format="%d/%m/%y", errors="coerce")
    return parsed.fillna(short)


# One club under two Football-Data names in different seasons: its history must be one history.
# FC Edinburgh is the 2022/23 name of Edinburgh City (Scotland), so the club's Elo and form restarted in 2023.
CLUB_RENAMES = {"FC Edinburgh": "Edinburgh City"}

# Verified one-off Football-Data division correction. The 17 Dec 2026 Crewe Alexandra –
# Salford City fixture is an EFL League Two match (E3), but fixtures.csv lists it as E2.
# Keep this exact-match override narrow: other E2 fixtures and dates must remain untouched.
# Verified against the published fixture listing on 15 Dec 2026.
KNOWN_FIXTURE_LEAGUE_OVERRIDES = {
    ("E2", "2026-12-17", "crewe", "salford"): "E3",
}


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert a raw Football-Data frame (results or fixtures) to canonical form."""
    if raw.empty or "Div" not in raw.columns:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)

    raw = raw.loc[raw["HomeTeam"].notna() & raw["AwayTeam"].notna() & raw["Date"].notna()]
    df = pd.DataFrame(index=raw.index)
    df["league"] = raw["Div"].astype(str).str.strip()
    df["date"] = _parse_dates(raw["Date"].astype(str).str.strip())
    df["time"] = raw["Time"].astype(str).str.strip() if "Time" in raw.columns else ""
    df.loc[~df["time"].str.match(r"^\d{1,2}:\d{2}$"), "time"] = ""
    df["home_team"] = raw["HomeTeam"].astype(str).str.strip().replace(CLUB_RENAMES)
    df["away_team"] = raw["AwayTeam"].astype(str).str.strip().replace(CLUB_RENAMES)

    # Correct only explicitly verified source misclassifications, before country, season and
    # match_id are derived. This makes an E2 source row share the canonical E3 identity with
    # the correctly classified API fixture, so normal deduplication keeps a single match.
    league_keys = [
        (league, day.strftime("%Y-%m-%d"), slug(home), slug(away))
        for league, day, home, away in zip(df["league"], df["date"], df["home_team"], df["away_team"])
    ]
    corrected_leagues = [KNOWN_FIXTURE_LEAGUE_OVERRIDES.get(key, key[0]) for key in league_keys]
    if corrected_leagues != df["league"].tolist():
        log.warning("corrected known Football-Data league assignment(s): %s", [
            (key, target) for key, target in zip(league_keys, corrected_leagues) if target != key[0]
        ])
        df["league"] = corrected_leagues

    for src, dst in STAT_COLUMNS.items():
        if src in raw.columns:
            df[dst] = raw[src] if dst == "result" else pd.to_numeric(raw[src], errors="coerce")
        else:
            df[dst] = np.nan
    for dst, candidates in ODDS_SOURCES.items():
        df[dst] = _pick_first(raw, candidates)
    df["odds_ah_line"] = _pick_first(raw, AH_LINE_SOURCES)
    # Odds of 1.0 or less are data errors, not prices.
    for col in ODDS_SOURCES:
        df.loc[df[col] <= 1.0, col] = np.nan

    df = df.loc[df["date"].notna()].copy()
    df["played"] = df["home_goals"].notna() & df["away_goals"].notna()
    goal_diff = df["home_goals"] - df["away_goals"]
    df["result"] = np.where(~df["played"], None,
                            np.where(goal_diff > 0, "H", np.where(goal_diff < 0, "A", "D")))
    # A played match must have a result; stats of an unplayed one must be empty.
    stat_cols = [c for c in STAT_COLUMNS.values() if c != "result"]
    df.loc[~df["played"], stat_cols] = np.nan

    df["country"] = df["league"].map(league_country)
    calendars = df["league"].map(lambda c: get_league(c).calendar)
    df["season"] = [config.season_of(d, c) for d, c in zip(df["date"], calendars)]
    df["season"] = df["season"].astype(int)
    kickoff_time = df["time"].where(df["time"] != "", "00:00")
    df["kickoff"] = pd.to_datetime(df["date"].dt.strftime("%Y-%m-%d") + " " + kickoff_time,
                                   errors="coerce")
    df["match_id"] = [make_match_id(lg, d, h, a) for lg, d, h, a in
                      zip(df["league"], df["date"], df["home_team"], df["away_team"])]
    return df[CANONICAL_COLUMNS].reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove true duplicates only.

    Rows describe the same match when they share ``match_id`` (league,
    date, home, away). Among duplicates a played row wins over a fixture,
    then the most complete row wins. Matches between the same teams on
    other dates (another season, the second meeting of a season) are kept.
    """
    if df.empty:
        return df
    df = df.assign(_played=df["played"].astype(int),
                   _filled=df[NUMERIC_COLUMNS].notna().sum(axis=1))
    df = df.sort_values(["match_id", "_played", "_filled"], ascending=[True, False, False])
    df = df.drop_duplicates("match_id", keep="first")
    return df.drop(columns=["_played", "_filled"]).reset_index(drop=True)


def drop_stale_fixtures(df: pd.DataFrame, window_days: int = 60) -> pd.DataFrame:
    """Drop unplayed rows that a played row of the same pairing replaced.

    A fixture whose result was then published under a different date
    (rescheduled match) would otherwise survive as a phantom upcoming match.
    Only played rows of the same league and pairing within ``window_days``
    count, so a genuine later meeting of the same teams is kept.
    """
    played = df.loc[df["played"], ["league", "home_team", "away_team", "date"]]
    pending = df.loc[~df["played"], ["league", "home_team", "away_team", "date"]].reset_index()
    if played.empty or pending.empty:
        return df
    pairs = pending.merge(played, on=["league", "home_team", "away_team"], suffixes=("", "_res"))
    close = (pairs["date_res"] - pairs["date"]).dt.days.abs() <= window_days
    stale = set(pairs.loc[close, "index"])
    return df.drop(index=list(stale)).reset_index(drop=True)


def _double_booked(df: pd.DataFrame) -> list[set]:
    sides = [df[["league", "date", side]].rename(columns={side: "team"}).assign(row=df.index)
             for side in ("home_team", "away_team")]
    long = pd.concat(sides)
    long = long.loc[long.groupby(["league", "date", "team"])["row"].transform("nunique") > 1]
    return list(long.groupby(["league", "date", "team"])["row"].apply(set))


def drop_double_bookings(df: pd.DataFrame, source_col: str = "_source") -> pd.DataFrame:
    """A team plays at most one match per league and day.

    When two rows put a team into two different matches, a provider row next to a Football-Data row is
    a mis-resolved team name and is dropped; that settles first, so a phantom does not take its
    opponent's real match with it. Provider rows that still contradict each other are all dropped
    (neither can be trusted). ``source_col`` is "fd" for Football-Data rows."""
    if df.empty:
        return df
    drop: set = set()
    for rows in _double_booked(df):
        fd = {r for r in rows if df.at[r, source_col] == "fd"}
        if fd:
            drop |= rows - fd
    rest = df.drop(index=list(drop))
    for rows in _double_booked(rest):
        if all(rest.at[r, source_col] != "fd" for r in rows):
            drop |= rows
    if drop:
        log.warning("dropped %d provider rows that book a team twice on one day: %s", len(drop),
                    sorted(df.loc[list(drop), "match_id"]))
    return df.drop(index=list(drop)).reset_index(drop=True)
