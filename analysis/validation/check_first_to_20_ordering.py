"""Regression check for first-to milestone ordering.

Run with:
    uv run python -m analysis.validation.check_first_to_20_ordering
"""

from __future__ import annotations

import pandas as pd

from analysis.analyses._ordering import order_game_plays
from analysis.data_loader import load

_KNOWN_BAD_GAME_IDS = (
    "401745913",
    "401745980",
    "401746001",
    "401746069",
    "401746076",
    "401746082",
)
_EXPECTED_SAFE_FIRST_TO_10 = {
    "401745913": "away",
    "401745980": "away",
    "401746001": "home",
    "401746069": "home",
    "401746076": "home",
    "401746082": "home",
}


def _legacy_first_side(game_plays: pd.DataFrame, milestone: int = 10) -> str | None:
    ordered = game_plays.sort_values("play_id")
    reached = ordered[
        (ordered["home_score"] >= milestone) | (ordered["away_score"] >= milestone)
    ]
    if reached.empty:
        return None

    row = reached.iloc[0]
    home_reached = row["home_score"] >= milestone
    away_reached = row["away_score"] >= milestone
    if home_reached and not away_reached:
        return "home"
    if away_reached and not home_reached:
        return "away"
    if home_reached and away_reached:
        if row["home_score"] < row["away_score"]:
            return "home"
        if row["away_score"] < row["home_score"]:
            return "away"
    return None


def _safe_first_side(game_plays: pd.DataFrame, milestone: int = 10) -> str | None:
    ordered = order_game_plays(game_plays)
    prev_home = ordered["home_score"].shift(1)
    prev_away = ordered["away_score"].shift(1)
    reached = ordered[
        (ordered["home_score"] >= milestone) | (ordered["away_score"] >= milestone)
    ]
    if reached.empty:
        return None

    idx = int(reached.index[0])
    row = ordered.loc[idx]

    home_reached = row["home_score"] >= milestone
    away_reached = row["away_score"] >= milestone
    home_crossed = home_reached and (pd.isna(prev_home.loc[idx]) or prev_home.loc[idx] < milestone)
    away_crossed = away_reached and (pd.isna(prev_away.loc[idx]) or prev_away.loc[idx] < milestone)

    if home_crossed and not away_crossed:
        return "home"
    if away_crossed and not home_crossed:
        return "away"
    if home_reached and not away_reached:
        return "home"
    if away_reached and not home_reached:
        return "away"
    return None


def main() -> None:
    data = load(years=[2025])
    plays = data.plays.copy()
    plays["game_id"] = plays["game_id"].astype(str)
    needed = plays[plays["game_id"].isin(_KNOWN_BAD_GAME_IDS)][
        ["game_id", "play_id", "half", "secs_remaining", "home_score", "away_score"]
    ].dropna(subset=["home_score", "away_score"])

    seen_differences = 0
    for game_id in _KNOWN_BAD_GAME_IDS:
        game_plays = needed[needed["game_id"] == game_id]
        legacy = _legacy_first_side(game_plays)
        safe = _safe_first_side(game_plays)
        expected = _EXPECTED_SAFE_FIRST_TO_10[game_id]

        if safe != expected:
            raise SystemExit(
                f"{game_id}: expected safe first-to-10={expected}, got {safe}"
            )
        if legacy != safe:
            seen_differences += 1

    if seen_differences == 0:
        raise SystemExit("Expected at least one legacy-vs-safe difference, found none.")

    print(
        "OK: ordering regression check passed "
        f"(legacy differs on {seen_differences}/{len(_KNOWN_BAD_GAME_IDS)} games)."
    )


if __name__ == "__main__":
    main()
