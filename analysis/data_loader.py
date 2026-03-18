from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_DEFAULT_DATA_DIR = Path(__file__).parent.parent / "data" / "march_madness"

_SCHEDULE_DTYPES = {
    "game_id": str,
    "away_rank": "Int64",
    "home_rank": "Int64",
    "away_score": "Int64",
    "home_score": "Int64",
    "attendance": "Int64",
}

_PBP_DTYPES = {
    "game_id": str,
    "half": "Int64",
    "secs_remaining": "Int64",
    "secs_remaining_absolute": "Int64",
    "home_score": "Int64",
    "away_score": "Int64",
    "score_diff": "Int64",
    "score_value": "Int64",
    "points_attempted": "Int64",
    "play_length": "Int64",
    "three_pt": bool,
    "free_throw": bool,
    "scoring_play": bool,
    "foul": bool,
}


@dataclass(frozen=True)
class TournamentData:
    """Immutable container for merged tournament data across all years."""

    schedule: pd.DataFrame
    plays: pd.DataFrame


def _load_year(year_dir: Path, year: int) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    schedule_path = year_dir / "schedule.csv"
    if not schedule_path.exists():
        return None, None

    schedule = pd.read_csv(schedule_path, dtype=_SCHEDULE_DTYPES)
    schedule["year"] = year

    game_ids = set(schedule["game_id"].astype(str))
    pbp_frames: list[pd.DataFrame] = []

    for csv_path in year_dir.glob("*.csv"):
        if csv_path.name == "schedule.csv":
            continue
        stem = csv_path.stem
        if stem not in game_ids:
            continue
        try:
            df = pd.read_csv(csv_path, dtype=_PBP_DTYPES, low_memory=False)
            df["year"] = year
            pbp_frames.append(df)
        except Exception:
            pass

    plays = pd.concat(pbp_frames, ignore_index=True) if pbp_frames else pd.DataFrame()
    return schedule, plays


def load(
    data_dir: Path = _DEFAULT_DATA_DIR,
    years: list[int] | None = None,
) -> TournamentData:
    """Load and merge schedule and play-by-play data for all (or selected) years.

    Results are cached by argument values so repeated calls within a session
    are free after the first load.
    """
    return _cached_load(data_dir, tuple(sorted(years)) if years else None)


@functools.lru_cache(maxsize=8)
def _cached_load(
    data_dir: Path,
    years_tuple: tuple[int, ...] | None,
) -> TournamentData:
    available_years = sorted(
        int(p.name) for p in data_dir.iterdir() if p.is_dir() and p.name.isdigit()
    )

    if years_tuple is not None:
        selected_years = [y for y in years_tuple if y in available_years]
    else:
        selected_years = available_years

    schedule_frames: list[pd.DataFrame] = []
    pbp_frames: list[pd.DataFrame] = []

    for year in selected_years:
        year_dir = data_dir / str(year)
        sched, plays = _load_year(year_dir, year)
        if sched is not None:
            schedule_frames.append(sched)
        if plays is not None and not plays.empty:
            pbp_frames.append(plays)

    schedule = (
        pd.concat(schedule_frames, ignore_index=True) if schedule_frames else pd.DataFrame()
    )
    plays = pd.concat(pbp_frames, ignore_index=True) if pbp_frames else pd.DataFrame()

    return TournamentData(schedule=schedule, plays=plays)
