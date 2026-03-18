#!/usr/bin/env python3
"""
ESPN NCAA Men's Basketball Tournament Play-by-Play Scraper

Scrapes play-by-play data for all NCAA Tournament (March Madness) games
from ESPN's public JSON APIs, organized by tournament year.

Directory output:
    {output_dir}/{year}/
        schedule.csv      <- all tournament games (round, attendance, venue_id, venue, etc.)
        {game_id}.csv     <- per-game PBP (includes round column)

Usage:
    python scrape_espn_pbp.py                               # all available years
    python scrape_espn_pbp.py --year 2024                   # single year
    python scrape_espn_pbp.py --start-year 2010 --end-year 2024
    python scrape_espn_pbp.py --year 2024 --fresh --delay 0.5 -v
"""

import argparse
import json
import logging
import math
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/scoreboard"
)
SUMMARY_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/summary"
)

DEFAULT_OUTPUT_DIR = "data/march_madness"
# Minimal delay ESPN's public API tolerates; use --delay if you see 429/rate limits.
DEFAULT_DELAY = 0.05
MAX_RETRIES = 4

# Earliest year ESPN's scoreboard API returns tournament events with groups=100 (verified: 2009 has events, 2008 and earlier return 0).
EARLIEST_YEAR = 2009

# Tournament was cancelled due to COVID-19.
CANCELLED_YEARS = {2020}

# The tournament window (March 13 – April 10) covers every year:
# First Four / First Round (Thu–Fri ~March 16–22) through Championship (~April 7).
TOURNAMENT_WINDOW_START = (3, 13)  # (month, day)
TOURNAMENT_WINDOW_END = (4, 10)    # (month, day)

# Regex patterns to identify NCAA Tournament events from ESPN note headlines.
# ESPN uses "Men's Basketball Championship" (not "NCAA Tournament") as the headline prefix.
_RE_NCAA_TOURNEY = re.compile(
    r"ncaa\s+(?:men['\u2019s]*\s+)?(?:basketball\s+)?tournament",
    re.IGNORECASE,
)
_RE_MENS_BASKETBALL_CHAMPIONSHIP = re.compile(
    r"men['\u2019s]*\s+basketball\s+championship",
    re.IGNORECASE,
)
# NIT events share seasontype=3 and must be excluded.
_RE_NIT = re.compile(r"\bNIT\b")

# Maps ESPN note headline fragments to canonical round names, in priority order.
# Covers both spelled-out ("First Round") and ordinal ("1st Round") ESPN formats.
_ROUND_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"first\s+four", re.IGNORECASE), "First Four"),
    (re.compile(r"(?:first|1st)\s+round", re.IGNORECASE), "First Round"),
    (re.compile(r"(?:second|2nd)\s+round", re.IGNORECASE), "Second Round"),
    (re.compile(r"sweet\s+(?:16|sixteen)", re.IGNORECASE), "Sweet 16"),
    (re.compile(r"elite\s+(?:8|eight)", re.IGNORECASE), "Elite Eight"),
    (re.compile(r"final\s+four", re.IGNORECASE), "Final Four"),
    (re.compile(r"(?:national\s+)?championship", re.IGNORECASE), "Championship"),
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tournament window helpers
# ---------------------------------------------------------------------------

def _tournament_dates(year: int) -> Tuple[date, date]:
    """Return the (start, end) date range to scan for a given tournament year."""
    start = date(year, *TOURNAMENT_WINDOW_START)
    end = date(year, *TOURNAMENT_WINDOW_END)
    return start, end


def _available_years() -> List[int]:
    """Return all years for which the tournament was held, from EARLIEST_YEAR to today."""
    current_year = date.today().year
    return [y for y in range(EARLIEST_YEAR, current_year + 1) if y not in CANCELLED_YEARS]


# ---------------------------------------------------------------------------
# NCAA Tournament event identification
# ---------------------------------------------------------------------------

EVENT_TXT_DIR = Path("data/event_txt")


def _event_notes_headlines(event: dict) -> List[str]:
    """Return all note headlines from the first competition, or [] if none."""
    comps = event.get("competitions", [])
    if not comps:
        return []
    notes = comps[0].get("notes", [])
    return [n.get("headline", "") or "" for n in notes]


def _is_ncaa_tournament_event(event: dict) -> bool:
    """
    Write event as JSON text to data/event_txt/{event_id}.txt.
    Return True if the event is an NCAA Tournament (March Madness) game.

    Filter rules (all required):
    - season.type==3 and season.slug=="post-season"
    - At least one note headline contains "Men's Basketball Championship" (excludes NIT)
    - No note headline contains "NIT"
    - First competition type abbreviation is not "STD" (excludes First Four play-in / generic)
    """
    eid = event.get("id")
    if eid is not None:
        EVENT_TXT_DIR.mkdir(parents=True, exist_ok=True)
        path = EVENT_TXT_DIR / f"{eid}.txt"
        path.write_text(json.dumps(event, indent=2), encoding="utf-8")

    season = event.get("season", {})
    if season.get("type") != 3 or (season.get("slug") or "").lower() != "post-season":
        return False

    headlines = _event_notes_headlines(event)
    if not any(_RE_MENS_BASKETBALL_CHAMPIONSHIP.search(h) for h in headlines):
        return False
    if any(_RE_NIT.search(h) for h in headlines):
        return False

    comps = event.get("competitions", [])
    if comps:
        comp_type = comps[0].get("type", {}) or {}
        if (comp_type.get("abbreviation") or "").upper() == "STD":
            return False

    return True


def _parse_round(event: dict) -> Optional[str]:
    """Extract the canonical tournament round name from an event's notes."""
    notes = event.get("notes", [])
    for note in notes:
        headline = note.get("headline", "")
        for pattern, round_name in _ROUND_PATTERNS:
            if pattern.search(headline):
                return round_name
    return None


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get(url: str, params: dict = None, base_delay: float = DEFAULT_DELAY) -> Optional[dict]:
    """GET a URL with exponential-backoff retry. Returns parsed JSON or None."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=20)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            if attempt < MAX_RETRIES - 1:
                wait = base_delay * (2 ** attempt)
                logger.warning("HTTP %s on attempt %d — retrying in %.1fs", status, attempt + 1, wait)
                time.sleep(wait)
            else:
                logger.error("Failed after %d attempts: %s (HTTP %s)", MAX_RETRIES, url, status)
                return None
        except requests.RequestException as exc:
            if attempt < MAX_RETRIES - 1:
                wait = base_delay * (2 ** attempt)
                logger.warning("Request error on attempt %d: %s — retrying in %.1fs", attempt + 1, exc, wait)
                time.sleep(wait)
            else:
                logger.error("Request failed after %d attempts: %s", MAX_RETRIES, url)
                return None
    return None


# ---------------------------------------------------------------------------
# Scoreboard / Schedule
# ---------------------------------------------------------------------------
# ESPN scoreboard uses "groups" (not seasontype) per hoopR/sportsdataverse:
# https://github.com/sportsdataverse/hoopR/blob/main/R/espn_mbb_data.R
# groups 56, 55, 50, 100 are used to get all games for a date (regular + postseason).
MBB_SCOREBOARD_GROUPS = ('56', '55', '50', '100')


def fetch_scoreboard(date_obj: date, delay: float = DEFAULT_DELAY) -> Optional[dict]:
    """
    Fetch the ESPN MBB scoreboard for a given date.

    Uses the same API pattern as hoopR: request by groups and dates (no seasontype).
    Merges events from all groups and dedupes by game id so we don't miss tournament games.
    """
    date_str = date_obj.strftime("%Y%m%d")
    seen_ids: set = set()
    merged_events: list = []

    for group in MBB_SCOREBOARD_GROUPS:
        time.sleep(delay)
        params = {
            "groups": group,
            "limit": "1000",
            "dates": date_str,
        }
        data = _get(SCOREBOARD_URL, params=params, base_delay=delay)
        if not data or "events" not in data:
            continue
        for event in data.get("events", []):
            eid = event.get("id")
            if eid and eid not in seen_ids:
                seen_ids.add(eid)
                merged_events.append(event)

    if not merged_events:
        return None
    return {"events": merged_events}


def parse_schedule(scoreboard: dict, date_obj: date) -> pd.DataFrame:
    """
    Extract a schedule DataFrame from a raw scoreboard API response,
    filtered to NCAA Tournament games only.

    Returns a DataFrame with columns:
        game_id, date, round, away, home, away_rank, home_rank, away_score, home_score,
        attendance, venue_id, venue
    """
    cols = ["game_id", "date", "round", "away", "home",
            "away_rank", "home_rank", "away_score", "home_score",
            "attendance", "venue_id", "venue"]
    if not scoreboard or "events" not in scoreboard:
        return pd.DataFrame(columns=cols)

    rows = []
    for event in scoreboard.get("events", []):
        if not _is_ncaa_tournament_event(event):
            continue

        game_id = event.get("id")
        round_name = _parse_round(event)
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]

        attendance = _to_int(comp.get("attendance"))
        venue_obj = comp.get("venue") or {}
        venue_id = venue_obj.get("id")
        if venue_id is not None:
            venue_id = str(venue_id)
        venue_name = venue_obj.get("fullName") or ""

        home_team = away_team = None
        home_score = away_score = None
        home_rank = away_rank = None

        for competitor in comp.get("competitors", []):
            team_name = competitor.get("team", {}).get("displayName", "")
            score = _to_int(competitor.get("score"))
            rank_info = competitor.get("curatedRank", {})
            rank = rank_info.get("current")
            if rank is not None and rank >= 99:
                rank = None

            if competitor.get("homeAway") == "home":
                home_team = team_name
                home_score = score
                home_rank = rank
            else:
                away_team = team_name
                away_score = score
                away_rank = rank

        rows.append({
            "game_id": game_id,
            "date": date_obj.isoformat(),
            "round": round_name,
            "away": away_team,
            "home": home_team,
            "away_rank": away_rank,
            "home_rank": home_rank,
            "away_score": away_score,
            "home_score": home_score,
            "attendance": attendance,
            "venue_id": venue_id,
            "venue": venue_name,
        })

    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Game summary / PBP
# ---------------------------------------------------------------------------

def fetch_game_summary(game_id: str, delay: float = DEFAULT_DELAY) -> Optional[dict]:
    """Fetch the ESPN game summary JSON for a given game_id."""
    time.sleep(delay)
    return _get(SUMMARY_URL, params={"event": str(game_id)}, base_delay=delay)


# ---- Utility converters ----

def _to_int(val) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _to_float(val) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_clock(clock_str: str) -> int:
    """Parse a 'MM:SS' clock string into total seconds remaining in the period."""
    if not clock_str:
        return 0
    parts = str(clock_str).split(":")
    try:
        minutes = int(parts[0])
        seconds = int(parts[1]) if len(parts) > 1 else 0
        return minutes * 60 + seconds
    except (ValueError, IndexError):
        return 0


def _secs_remaining(period: int, clock_secs: int) -> Tuple[int, int]:
    """
    Compute (secs_remaining, secs_remaining_absolute) for a play.

    NCAA basketball has two 20-minute halves (1200s each) plus 5-minute OT
    periods (300s each).

    secs_remaining:
      half=1 → clock_secs + 1200   (clock + full 2nd half)
      half=2 → clock_secs
      OT     → clock_secs          (each OT period treated independently)
    """
    if period == 1:
        secs_rem = clock_secs + 1200
    elif period == 2:
        secs_rem = clock_secs
    else:
        secs_rem = clock_secs
    return secs_rem, secs_rem


def _naive_win_prob(score_diff: int, secs_remaining_abs: int) -> float:
    """
    Estimate a naive win probability using only score differential and time.

    Uses a logistic approximation: log-odds proportional to score_diff scaled
    by the square root of time elapsed.
    """
    if secs_remaining_abs <= 0:
        if score_diff > 0:
            return 1.0
        elif score_diff < 0:
            return 0.0
        return 0.5
    total_secs = 2400.0
    elapsed = max(0.0, total_secs - secs_remaining_abs)
    scale = 0.0694 * math.sqrt(max(elapsed, 1.0) / total_secs)
    logit = scale * score_diff
    return 1.0 / (1.0 + math.exp(-logit))


# ---- Shot / play description parsing ----

_RE_MADE = re.compile(r'\bmade\b', re.IGNORECASE)
_RE_MISSED = re.compile(r'\bmissed\b', re.IGNORECASE)
_RE_THREE = re.compile(r'\bthree\b|\b3-pt\b|\bthree[\s-]point\b|\b3pt\b', re.IGNORECASE)
_RE_FREE_THROW = re.compile(r'\bfree throw\b', re.IGNORECASE)
_RE_FOUL = re.compile(r'\bfoul\b', re.IGNORECASE)
_RE_ASSIST = re.compile(r'[Aa]ssisted by (.+?)\.?\s*$')
_RE_SHOOTER_MADE = re.compile(r'^(.+?)\s+made\b', re.IGNORECASE)
_RE_SHOOTER_MISSED = re.compile(r'^(.+?)\s+missed\b', re.IGNORECASE)


def _parse_shot_info(text: str, shooting_play: bool):
    """
    Extract shot details from a play description string.

    Returns: (shot_outcome, shooter, assist, three_pt, free_throw)
    """
    shot_outcome = shooter = assist = None
    three_pt = free_throw = False

    if not shooting_play or not text:
        return shot_outcome, shooter, assist, three_pt, free_throw

    three_pt = bool(_RE_THREE.search(text))
    free_throw = bool(_RE_FREE_THROW.search(text))

    if _RE_MADE.search(text):
        shot_outcome = "made"
        m = _RE_SHOOTER_MADE.match(text)
        if m:
            shooter = m.group(1).strip()
    elif _RE_MISSED.search(text):
        shot_outcome = "missed"
        m = _RE_SHOOTER_MISSED.match(text)
        if m:
            shooter = m.group(1).strip()

    m = _RE_ASSIST.search(text)
    if m:
        assist = m.group(1).strip().rstrip(".")

    return shot_outcome, shooter, assist, three_pt, free_throw


def _resolve_team(team_id: str, home_id: str, away_id: str,
                  home_name: str, away_name: str) -> Optional[str]:
    """Map a team ID to its display name."""
    if team_id == home_id:
        return home_name
    if team_id == away_id:
        return away_name
    return None


def _action_team_label(team_name: Optional[str], home_name: str, away_name: str) -> Optional[str]:
    """Return 'home' or 'away' label for the acting team."""
    if team_name == home_name:
        return "home"
    if team_name == away_name:
        return "away"
    return None


# ---- Possession tracking ----

def _compute_possessions(
    plays_raw: list,
    home_name: str,
    away_name: str,
    home_id: str,
    away_id: str,
) -> Tuple[list, list]:
    """
    Infer possession_before and possession_after for each play.

    Uses a rule-based approach on play type and description:
      - Made field goal      → possession flips to other team
      - Missed field goal    → possession stays with shooting team (until rebound)
      - Offensive rebound    → same team keeps possession
      - Defensive rebound    → possession flips
      - Turnover / steal     → possession flips
      - Free throw (last)    → possession flips on made; stays on miss
    """
    n = len(plays_raw)
    poss_before: list = [None] * n
    poss_after: list = [None] * n

    current_poss: Optional[str] = None

    for i, play in enumerate(plays_raw):
        text = play.get("text", "")
        text_lower = text.lower()
        play_type = play.get("type", {}).get("text", "").lower()
        is_shooting = play.get("shootingPlay", False)
        team_id = play.get("team", {}).get("id")
        team_name = _resolve_team(team_id, home_id, away_id, home_name, away_name)
        other_team = away_name if team_name == home_name else home_name

        poss_before[i] = current_poss

        if team_name is None:
            poss_after[i] = current_poss
        elif is_shooting:
            if _RE_MADE.search(text):
                if _RE_FREE_THROW.search(text):
                    is_last_ft = bool(re.search(
                        r'\b(\d)\s+of\s+\1\b|free throw$', text, re.IGNORECASE
                    ))
                    if is_last_ft:
                        current_poss = other_team
                    else:
                        current_poss = team_name
                else:
                    current_poss = other_team
            else:
                current_poss = team_name
            poss_after[i] = current_poss
        elif "offensive rebound" in text_lower or ("rebound" in play_type and team_name == current_poss):
            current_poss = team_name
            poss_after[i] = current_poss
        elif "defensive rebound" in text_lower or ("rebound" in play_type and team_name != current_poss):
            current_poss = team_name
            poss_after[i] = current_poss
        elif "rebound" in play_type or "rebound" in text_lower:
            current_poss = team_name
            poss_after[i] = current_poss
        elif "turnover" in play_type or "turnover" in text_lower:
            current_poss = other_team
            poss_after[i] = current_poss
        elif "steal" in text_lower:
            current_poss = team_name
            poss_after[i] = current_poss
        elif "jump ball" in text_lower:
            current_poss = team_name
            poss_after[i] = current_poss
        elif "end of" in text_lower or "start of" in text_lower:
            poss_after[i] = current_poss
        else:
            poss_after[i] = current_poss

        if poss_before[i] is None and poss_after[i] is not None:
            poss_before[i] = poss_after[i]

    return poss_before, poss_after


# ---- Core parse function ----

# Column order for PBP CSV (used for empty-Dataset output so empty files have headers).
PBP_COLUMNS = [
    "game_id", "date", "round", "home", "away", "play_id", "espn_play_id", "half",
    "time_remaining_half", "secs_remaining", "secs_remaining_absolute", "description",
    "short_description", "action_team", "home_score", "away_score", "score_diff",
    "score_value", "points_attempted", "play_length", "scoring_play", "foul",
    "type_id", "type_text", "win_prob", "naive_win_prob", "home_time_out_remaining",
    "away_time_out_remaining", "home_favored_by", "total_line", "referees",
    "arena_location", "arena", "capacity", "attendance", "shot_x", "shot_y",
    "shot_team", "shot_outcome", "shooter", "assist", "three_pt", "free_throw",
    "possession_before", "possession_after", "wrong_time", "wallclock", "participants",
]


def _empty_pbp_df() -> pd.DataFrame:
    return pd.DataFrame(columns=PBP_COLUMNS)


def parse_pbp(summary: dict, game_id: str, date_obj: date, round_name: Optional[str] = None) -> pd.DataFrame:
    """
    Parse an ESPN game summary JSON into a PBP DataFrame.

    Includes a `round` column populated from the round_name argument.
    """
    if not summary:
        return _empty_pbp_df()

    # --- Teams ---
    header = summary.get("header", {})
    comps = header.get("competitions", [{}])
    comp_header = comps[0] if comps else {}

    home_name = away_name = None
    home_id = away_id = None

    for competitor in comp_header.get("competitors", []):
        tid = competitor.get("team", {}).get("id")
        tname = competitor.get("team", {}).get("displayName", "")
        if competitor.get("homeAway") == "home":
            home_name, home_id = tname, tid
        else:
            away_name, away_id = tname, tid

    if not home_name or not away_name:
        logger.warning("Could not determine teams for game %s", game_id)
        return _empty_pbp_df()

    # --- Odds / betting lines ---
    home_favored_by = None
    total_line = None
    odds_list = summary.get("odds", [])
    if odds_list:
        odds = odds_list[0]
        spread = _to_float(odds.get("spread"))
        if spread is not None:
            home_favored_by = -spread
        total_line = _to_float(odds.get("overUnder"))

    if home_favored_by is None:
        predictor = summary.get("predictor", {})
        home_team_pred = predictor.get("homeTeam", {})
        spread_val = _to_float(home_team_pred.get("gameProjection"))
        if spread_val is not None:
            home_favored_by = spread_val

    # --- Venue & officials ---
    game_info = summary.get("gameInfo", {})
    venue = game_info.get("venue", {})
    arena = venue.get("fullName")
    addr = venue.get("address", {})
    city = addr.get("city")
    state = addr.get("state")
    if city and state:
        arena_location = f"{city}, {state}"
    elif city:
        arena_location = city
    else:
        arena_location = None
    capacity = _to_int(venue.get("capacity"))

    attendance = _to_int(comp_header.get("attendance"))

    officials = game_info.get("officials", [])
    referees = (
        ", ".join(o.get("displayName", "") for o in officials if o.get("displayName"))
        or None
    )

    # --- Win probability map: sequenceNumber → homeWinPercentage ---
    win_prob_map: Dict[str, float] = {}
    for entry in summary.get("winprobability", []):
        pid = str(entry.get("playId", ""))
        wp = _to_float(entry.get("homeWinPercentage"))
        if pid and wp is not None:
            win_prob_map[pid] = wp

    # --- Shot chart coordinates: sequenceNumber → (x, y) ---
    shot_coord_map: Dict[str, tuple] = {}
    shot_chart = summary.get("shotchart", {})
    for shot in shot_chart.get("shots", []):
        seq = str(shot.get("sequenceNumber", ""))
        x = _to_float(shot.get("coordinate", {}).get("x"))
        y = _to_float(shot.get("coordinate", {}).get("y"))
        if seq:
            shot_coord_map[seq] = (x, y)

    # --- Plays ---
    plays_raw = summary.get("plays", [])
    if not plays_raw:
        logger.warning("No plays found for game %s", game_id)
        return _empty_pbp_df()

    poss_before, poss_after = _compute_possessions(
        plays_raw, home_name, away_name, home_id, away_id
    )

    rows = []
    prev_secs_rem: Optional[int] = None
    prev_period: Optional[int] = None

    for idx, play in enumerate(plays_raw):
        seq_num = str(play.get("sequenceNumber", idx + 1))
        play_id = _to_int(seq_num)
        period = play.get("period", {}).get("number", 1)
        clock_disp = play.get("clock", {}).get("displayValue", "")
        clock_secs = _parse_clock(clock_disp)
        secs_rem, secs_abs = _secs_remaining(period, clock_secs)

        text = play.get("text", "")
        home_score = _to_int(play.get("homeScore")) or 0
        away_score = _to_int(play.get("awayScore")) or 0
        score_diff = home_score - away_score
        scoring_play = bool(play.get("scoringPlay", False))

        team_id = play.get("team", {}).get("id")
        team_name = _resolve_team(team_id, home_id, away_id, home_name, away_name)
        action_team = _action_team_label(team_name, home_name, away_name)

        is_shooting = bool(play.get("shootingPlay", False))
        is_foul = bool(_RE_FOUL.search(text))

        win_prob = win_prob_map.get(seq_num)
        naive_wp = _naive_win_prob(score_diff, secs_abs)

        shot_outcome, shooter, assist, three_pt, free_throw = _parse_shot_info(text, is_shooting)

        coord = shot_coord_map.get(seq_num, (None, None))
        shot_x, shot_y = coord
        if shot_x is None and shot_y is None and is_shooting:
            # Preserve inline coordinate from play when shotchart has no entry
            coord_obj = play.get("coordinate") or {}
            shot_x = _to_float(coord_obj.get("x"))
            shot_y = _to_float(coord_obj.get("y"))
        shot_team = team_name if is_shooting else None

        home_to = _to_int(play.get("homeTimeoutRemaining"))
        away_to = _to_int(play.get("awayTimeoutRemaining"))

        if prev_secs_rem is not None and prev_period == period:
            play_length = max(0, prev_secs_rem - secs_rem)
        else:
            play_length = 0

        wrong_time = bool(play.get("wrongTime", False))

        # Raw API fields we preserve so no PBP data is discarded
        play_type = play.get("type") or {}
        participants = play.get("participants")
        participants_json = None
        if participants is not None:
            try:
                participants_json = json.dumps(participants) if participants else None
            except (TypeError, ValueError):
                participants_json = None

        rows.append({
            "game_id": game_id,
            "date": date_obj.isoformat(),
            "round": round_name,
            "home": home_name,
            "away": away_name,
            "play_id": play_id,
            "espn_play_id": play.get("id"),
            "half": period,
            "time_remaining_half": clock_disp,
            "secs_remaining": secs_rem,
            "secs_remaining_absolute": secs_abs,
            "description": text,
            "short_description": play.get("shortDescription"),
            "action_team": action_team,
            "home_score": home_score,
            "away_score": away_score,
            "score_diff": score_diff,
            "score_value": _to_int(play.get("scoreValue")),
            "points_attempted": _to_int(play.get("pointsAttempted")),
            "play_length": play_length,
            "scoring_play": scoring_play,
            "foul": is_foul,
            "type_id": play_type.get("id"),
            "type_text": play_type.get("text"),
            "win_prob": win_prob,
            "naive_win_prob": naive_wp,
            "home_time_out_remaining": home_to,
            "away_time_out_remaining": away_to,
            "home_favored_by": home_favored_by,
            "total_line": total_line,
            "referees": referees,
            "arena_location": arena_location,
            "arena": arena,
            "capacity": capacity,
            "attendance": attendance,
            "shot_x": shot_x,
            "shot_y": shot_y,
            "shot_team": shot_team,
            "shot_outcome": shot_outcome,
            "shooter": shooter,
            "assist": assist,
            "three_pt": three_pt,
            "free_throw": free_throw,
            "possession_before": poss_before[idx],
            "possession_after": poss_after[idx],
            "wrong_time": wrong_time,
            "wallclock": play.get("wallclock"),
            "participants": participants_json,
        })

        prev_secs_rem = secs_rem
        prev_period = period

    return pd.DataFrame(rows, columns=PBP_COLUMNS)


# ---------------------------------------------------------------------------
# Per-year scrape loop
# ---------------------------------------------------------------------------

def scrape_year(year: int, output_dir: Path, delay: float, fresh: bool) -> None:
    """Scrape all NCAA Tournament games for a single year."""
    if year in CANCELLED_YEARS:
        logger.info("Skipping %d — tournament was cancelled.", year)
        return

    year_dir = output_dir / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)

    sched_path = year_dir / "schedule.csv"
    if not fresh and sched_path.exists():
        # Resume: only fetch PBP for games that don't already have a file.
        try:
            schedule_df = pd.read_csv(sched_path)
        except Exception as exc:
            logger.warning("Could not read %s: %s — will re-fetch schedule.", sched_path, exc)
            schedule_df = pd.DataFrame()
        if not schedule_df.empty and "game_id" in schedule_df.columns:
            missing = [
                row for _, row in schedule_df.iterrows()
                if not (year_dir / f"{row['game_id']}.csv").exists()
            ]
            if not missing:
                logger.info("=== %d | all PBP files already exist — skipping ===", year)
                return
            logger.info("=== %d | resuming: %d game(s) missing PBP ===", year, len(missing))
            for row in missing:
                game_id = str(row["game_id"])
                round_name = row.get("round")
                pbp_path = year_dir / f"{game_id}.csv"
                if pbp_path.exists():
                    continue
                try:
                    date_obj = datetime.strptime(str(row["date"]), "%Y-%m-%d").date()
                except (ValueError, TypeError):
                    date_obj = _tournament_dates(year)[0]
                logger.info(
                    "    Game %s (%s): %s @ %s",
                    game_id, round_name or "?", row.get("away"), row.get("home"),
                )
                summary = fetch_game_summary(game_id, delay=delay)
                if summary is None:
                    logger.warning("    No summary for game %s — skipping", game_id)
                    continue
                try:
                    pbp_df = parse_pbp(summary, game_id, date_obj, round_name=round_name)
                except Exception as exc:
                    logger.error("    Parse error for game %s: %s", game_id, exc, exc_info=True)
                    continue
                if pbp_df.empty:
                    time.sleep(1.5)
                    summary = fetch_game_summary(game_id, delay=delay)
                    if summary:
                        try:
                            pbp_df = parse_pbp(summary, game_id, date_obj, round_name=round_name)
                        except Exception:
                            pass
                pbp_df.to_csv(pbp_path, index=False)
                logger.info("    Saved %s (%d plays)", pbp_path.name, len(pbp_df))
            return

    start_date, end_date = _tournament_dates(year)
    logger.info("=== %d | scanning %s → %s ===", year, start_date, end_date)

    schedule_rows: List[dict] = []
    current = start_date

    while current <= end_date:
        # Skip dates in the future
        if current > date.today():
            current += timedelta(days=1)
            continue

        date_str = current.isoformat()
        scoreboard = fetch_scoreboard(current, delay=delay)

        if scoreboard is None:
            logger.debug("No scoreboard data for %s", date_str)
            current += timedelta(days=1)
            continue

        daily_schedule = parse_schedule(scoreboard, current)

        if daily_schedule.empty:
            logger.debug("No NCAA Tournament games on %s", date_str)
            current += timedelta(days=1)
            continue

        logger.info("  %s: %d tournament game(s)", date_str, len(daily_schedule))

        for _, row in daily_schedule.iterrows():
            game_id = str(row["game_id"])
            round_name = row.get("round")
            pbp_path = year_dir / f"{game_id}.csv"

            # Track schedule regardless of whether we scrape PBP
            schedule_rows.append(row.to_dict())

            if pbp_path.exists() and not fresh:
                logger.info("    [skip] %s already exists", pbp_path.name)
                continue

            logger.info(
                "    Game %s (%s): %s @ %s",
                game_id, round_name or "?", row.get("away"), row.get("home"),
            )

            summary = fetch_game_summary(game_id, delay=delay)
            if summary is None:
                logger.warning("    No summary for game %s — skipping", game_id)
                continue

            try:
                pbp_df = parse_pbp(summary, game_id, current, round_name=round_name)
            except Exception as exc:
                logger.error("    Parse error for game %s: %s", game_id, exc, exc_info=True)
                continue

            if pbp_df.empty:
                time.sleep(1.5)
                summary = fetch_game_summary(game_id, delay=delay)
                if summary:
                    try:
                        pbp_df = parse_pbp(summary, game_id, current, round_name=round_name)
                    except Exception:
                        pass
            pbp_df.to_csv(pbp_path, index=False)
            logger.info("    Saved %s (%d plays)", pbp_path.name, len(pbp_df))

        current += timedelta(days=1)

    # Write / update the year-level schedule
    if schedule_rows:
        schedule_df = pd.DataFrame(schedule_rows).drop_duplicates(subset="game_id")
        schedule_df.to_csv(sched_path, index=False)
        logger.info("  Schedule written: %s (%d games)", sched_path, len(schedule_df))
    else:
        logger.warning("  No tournament games found for %d.", year)


def scrape(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.year:
        years = [args.year]
    else:
        start = args.start_year or EARLIEST_YEAR
        end = args.end_year or date.today().year
        years = [y for y in range(start, end + 1) if y not in CANCELLED_YEARS]

    logger.info("Scraping %d tournament year(s): %s", len(years), years)

    for year in years:
        scrape_year(year, output_dir, delay=args.delay, fresh=args.fresh)

    logger.info("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape NCAA Tournament (March Madness) play-by-play data from ESPN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    year_group = parser.add_mutually_exclusive_group()
    year_group.add_argument(
        "--year",
        type=int,
        metavar="YYYY",
        help="Scrape a single tournament year (e.g. 2024).",
    )
    year_group.add_argument(
        "--start-year",
        dest="start_year",
        type=int,
        metavar="YYYY",
        help=f"First year to scrape (used with --end-year). Defaults to {EARLIEST_YEAR}.",
    )

    parser.add_argument(
        "--end-year",
        dest="end_year",
        type=int,
        metavar="YYYY",
        help="Last year to scrape (inclusive). Defaults to the current year.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Re-scrape games that already have a saved CSV.",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=DEFAULT_OUTPUT_DIR,
        metavar="DIR",
        help="Base directory for output data.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        metavar="SECS",
        help="Seconds to sleep between API requests (rate limiting).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.year:
        logger.info("Mode:         single year %d", args.year)
    else:
        start = args.start_year or EARLIEST_YEAR
        end = args.end_year or date.today().year
        logger.info("Mode:         years %d → %d", start, end)

    logger.info("Output dir:   %s", args.output_dir)
    logger.info("Delay:        %.1fs per request", args.delay)
    logger.info("Fresh scrape: %s", args.fresh)

    scrape(args)


if __name__ == "__main__":
    main()
