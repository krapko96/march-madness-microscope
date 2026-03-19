"""The Choke Clock: When do favorites lose their games?

Spaghetti plot of individual upset game score-differential traces,
colored by upset tier, with bold average lines on top.

Tiers: Minor (1–4 seed diff), Mild (5–6), Major (7–9), Cinderella (10+).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import (
    COLORS,
    TIER_COLORS,
    add_source_note,
    create_figure,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MIN_SEED_DIFF = 1
_TOTAL_SECS = 2400  # 40 minutes regulation
_BUCKET_SECS = 30   # time bucket size for trajectory

_TIERS: dict[str, tuple[int, int, str]] = {
    "Minor (1-4)":      (1,  4,  TIER_COLORS["Minor (1-4)"]),
    "Mild (5-6)":       (5,  6,  TIER_COLORS["Mild (5-6)"]),
    "Major (7-9)":      (7,  9,  TIER_COLORS["Major (7-9)"]),
    "Cinderella (10+)": (10, 99, TIER_COLORS["Cinderella (10+)"]),
}


class ChokeClock(Analysis):
    slug = "choke_clock"
    title = "The Choke Clock"
    description = "When do favorites lose their games?"

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        schedule = data.schedule.copy()
        plays = data.plays.copy()

        # --- identify favorites and seed diff ---
        schedule["fav_is_home"] = schedule["home_rank"] < schedule["away_rank"]
        schedule["fav_seed"] = schedule[["home_rank", "away_rank"]].min(axis=1)
        schedule["dog_seed"] = schedule[["home_rank", "away_rank"]].max(axis=1)
        schedule["seed_diff"] = schedule["dog_seed"] - schedule["fav_seed"]

        has_seeds = schedule["fav_seed"].notna() & schedule["dog_seed"].notna()
        big_games = schedule[has_seeds & (schedule["seed_diff"] >= _MIN_SEED_DIFF)].copy()

        # did the favorite win?
        big_games["fav_won"] = (
            (big_games["fav_is_home"] & (big_games["home_score"] > big_games["away_score"]))
            | (~big_games["fav_is_home"] & (big_games["away_score"] > big_games["home_score"]))
        )

        upsets = big_games[~big_games["fav_won"]].copy()

        # assign tier labels
        def _tier_label(sd: int) -> str:
            for label, (lo, hi, _) in _TIERS.items():
                if lo <= sd <= hi:
                    return label
            return "Other"

        upsets["tier"] = upsets["seed_diff"].apply(_tier_label)

        # --- merge play-by-play with upset metadata ---
        upset_ids = set(upsets["game_id"].astype(str))
        pbp_upsets = plays[plays["game_id"].astype(str).isin(upset_ids)].copy()
        pbp_upsets = pbp_upsets.merge(
            upsets[["game_id", "fav_is_home", "tier"]].assign(
                game_id=upsets["game_id"].astype(str)
            ),
            on="game_id",
            how="left",
        )

        pbp_upsets["fav_score_diff"] = np.where(
            pbp_upsets["fav_is_home"],
            pbp_upsets["score_diff"],
            -pbp_upsets["score_diff"],
        )
        pbp_upsets["dog_score_diff"] = -pbp_upsets["fav_score_diff"]

        pbp_upsets = pbp_upsets[pbp_upsets["secs_remaining_absolute"].notna()].copy()
        pbp_upsets["secs_elapsed"] = _TOTAL_SECS - pbp_upsets["secs_remaining_absolute"].clip(lower=0)
        pbp_upsets["time_bucket"] = (pbp_upsets["secs_elapsed"] // _BUCKET_SECS) * _BUCKET_SECS
        pbp_upsets["minutes_elapsed"] = pbp_upsets["time_bucket"] / 60

        # --- tiered averages ---
        trajectory = (
            pbp_upsets.groupby(["tier", "time_bucket"])
            .agg(avg_dog_diff=("dog_score_diff", "mean"))
            .reset_index()
        )
        trajectory["minutes_elapsed"] = trajectory["time_bucket"] / 60
        trajectory = trajectory[trajectory["time_bucket"] <= _TOTAL_SECS]

        # --- spaghetti: per-game, per-bucket traces ---
        spaghetti = (
            pbp_upsets.groupby(["tier", "game_id", "time_bucket"])
            .agg(dog_score_diff=("dog_score_diff", "last"))
            .reset_index()
        )
        spaghetti["minutes_elapsed"] = spaghetti["time_bucket"] / 60
        spaghetti = spaghetti[spaghetti["time_bucket"] <= _TOTAL_SECS]

        # Store supplementary data for plot()
        self._spaghetti = spaghetti
        self._n_upsets = len(upset_ids)
        self._tier_counts = upsets.groupby("tier")["game_id"].nunique().to_dict()

        return trajectory

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(figsize=(14, 8))

        ax.axhline(
            0,
            color="#e2e8f0",
            linewidth=1.8,
            linestyle="-",
            alpha=0.9,
            zorder=2,
        )
        ax.axvline(20, color=COLORS["neutral"], linewidth=0.8, linestyle=":", alpha=0.4)

        legend_handles = []
        for tier_label, (_, _, color) in _TIERS.items():
            tier_data = results[results["tier"] == tier_label]
            if tier_data.empty:
                continue

            # spaghetti traces
            spaghetti_tier = self._spaghetti[self._spaghetti["tier"] == tier_label]
            for _, game_df in spaghetti_tier.groupby("game_id"):
                ax.plot(
                    game_df["minutes_elapsed"],
                    game_df["dog_score_diff"],
                    color=color, alpha=0.07, linewidth=0.6, zorder=1,
                )

            # bold average line
            ax.plot(
                tier_data["minutes_elapsed"],
                tier_data["avg_dog_diff"],
                color=color, linewidth=2.8, zorder=3,
            )

            n = self._tier_counts.get(tier_label, 0)
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=2.5,
                       label=f"{tier_label}  (n={n})")
            )

        # halftime label positioned after data is plotted
        yl = ax.get_ylim()
        ax.text(20.3, yl[0] + (yl[1] - yl[0]) * 0.05,
                "Halftime", color=COLORS["neutral"], fontsize=12, va="bottom")

        ax.set_xlabel("Minutes Elapsed")
        ax.set_ylabel("Avg Score Differential (Underdog − Fav)")
        ax.set_xlim(0, 40)
        ax.legend(handles=legend_handles, loc="lower left")

        # --- Footer ---
        fig.text(
            0.01, 0.01,
            f"n = {self._n_upsets} upset games (2009–2025)",
            fontsize=12, color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.03, 1, 1.0])
        return fig
