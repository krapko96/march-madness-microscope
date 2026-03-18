"""The Point of No Return: When is the game actually over?

Phase diagram of game states (time remaining × score margin) with an
empirical 95% win-probability boundary curve. Everything above the
curve is "garbage time."
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, create_figure

_WIN_PROB_THRESHOLD = 0.90
_BUCKET_SECS = 60  # 1-minute buckets for boundary curve
_SMOOTH_WINDOW = 3
_BOUNDARY_COLOR = "#e2e8f0"  # slate-200 — high contrast against both dark bg and warm hexbin


class GarbageTime(Analysis):
    slug = "garbage_time"
    title = "The Point of No Return"
    description = "When is the game actually over? A phase diagram of garbage time."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()
        plays = plays.dropna(subset=["naive_win_prob", "secs_remaining_absolute"])

        plays["minutes_remaining"] = plays["secs_remaining_absolute"] / 60
        plays["abs_score_diff"] = plays["score_diff"].abs()
        plays["is_garbage"] = (
            (plays["naive_win_prob"] >= _WIN_PROB_THRESHOLD)
            | (plays["naive_win_prob"] <= 1 - _WIN_PROB_THRESHOLD)
        )

        # Empirical boundary: min |score_diff| that qualifies as garbage time
        # per 1-minute time bucket
        plays["time_bucket"] = (
            plays["secs_remaining_absolute"] // _BUCKET_SECS
        ) * _BUCKET_SECS
        garbage_plays = plays[plays["is_garbage"]]

        boundary = (
            garbage_plays.groupby("time_bucket")["abs_score_diff"]
            .min()
            .reset_index()
        )
        boundary["minutes_remaining"] = boundary["time_bucket"] / 60
        boundary = boundary.sort_values("minutes_remaining")
        boundary["abs_score_diff"] = (
            boundary["abs_score_diff"]
            .rolling(_SMOOTH_WINDOW, min_periods=1, center=True)
            .mean()
        )

        self._boundary = boundary
        self._garbage_pct = plays["is_garbage"].mean()
        self._total_plays = len(plays)

        return plays[["minutes_remaining", "abs_score_diff"]].copy()

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="The Point of No Return",
            subtitle=(
                "Every play in the NCAA Tournament mapped by time remaining"
                " and score margin"
            ),
            figsize=(14, 8),
        )

        cmap = LinearSegmentedColormap.from_list(
            "garbage",
            ["#1e293b", "#1e3a5a", "#2563EB", "#93c5fd"],
            N=256,
        )

        hb = ax.hexbin(
            results["minutes_remaining"],
            results["abs_score_diff"],
            gridsize=50,
            cmap=cmap,
            mincnt=1,
            linewidths=0.1,
            edgecolors="none",
        )

        # Boundary curve
        b = self._boundary
        ax.plot(
            b["minutes_remaining"],
            b["abs_score_diff"],
            color=_BOUNDARY_COLOR,
            linewidth=2.5,
            zorder=5,
        )

        # Shaded garbage time zone
        ax.fill_between(
            b["minutes_remaining"],
            b["abs_score_diff"],
            35,
            color=_BOUNDARY_COLOR,
            alpha=0.06,
            zorder=2,
        )

        # Annotation in the garbage zone
        ax.text(
            8,
            30,
            f"{self._garbage_pct:.1%} of all plays\nare garbage time",
            fontsize=13,
            fontweight="bold",
            color=_BOUNDARY_COLOR,
            alpha=0.9,
            ha="center",
            va="center",
            zorder=6,
        )
        ax.text(
            8,
            25,
            "Garbage time = one team has ≥90% win probability",
            fontsize=8,
            color=_BOUNDARY_COLOR,
            alpha=0.5,
            ha="center",
            va="center",
            zorder=6,
        )

        # Halftime reference
        ax.axvline(
            20, color=COLORS["neutral"], linewidth=0.8, linestyle=":", alpha=0.4
        )
        ax.text(
            20.3,
            0.5,
            "Halftime",
            color=COLORS["neutral"],
            fontsize=8,
            va="bottom",
        )

        ax.set_xlim(40, 0)
        ax.set_ylim(0, 35)
        ax.set_xlabel("Minutes Remaining")
        ax.set_ylabel("Absolute Score Differential")

        # Colorbar
        cb = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label("Play density", fontsize=9, color="#94a3b8")
        cb.ax.tick_params(colors="#94a3b8")
        cb.outline.set_edgecolor("#334155")

        # Footer
        fig.text(
            0.13,
            0.02,
            f"n = {self._total_plays:,} plays · NCAA Tournament",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
        return fig
