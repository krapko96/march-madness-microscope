"""Crowd Wants Upsets: Does a bigger crowd mean more chaos?

For every game with known attendance, buckets games by crowd size and
computes the upset rate per bucket. Reveals whether high-attendance
games — typically held in marquee venues — produce more or fewer upsets
than quiet early-round sites.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import (
    COLORS,
    add_source_note,
    add_threshold_line,
    create_figure,
)

_ATTENDANCE_BUCKETS = [0, 5_000, 10_000, 15_000, 20_000, 30_000]
# Minimum seed differential required for a win to count as an upset.
# E.g. 1 means any higher seed beating a lower seed counts; 3 means only
# meaningful mismatches (e.g. a 10 over a 7) are included.
_MIN_SEED_DIFF_FOR_UPSET = 2
# Only include games from the first N calendar days of each year's tournament.
# Days 1–4 correspond to the Round of 64 and Round of 32 — the two opening
# rounds played Thursday/Friday and Saturday/Sunday of the first weekend.
_FIRST_ROUNDS_DAYS = 4


def _fmt_k(n: float) -> str:
    """Format a number as a compact thousands string, e.g. 12500 -> '12.5k'."""
    if n >= 1_000:
        v = n / 1_000
        return f"{v:.0f}k" if v == int(v) else f"{v:.1f}k"
    return str(int(n))


class CrowdWantsUpsets(Analysis):
    slug = "crowd_wants_upsets"
    title = "Crowd Wants Upsets"
    description = "Does a bigger crowd mean more chaos?"

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        schedule = data.schedule.copy()

        schedule["date"] = pd.to_datetime(schedule["date"], errors="coerce")

        # Keep only the first _FIRST_ROUNDS_DAYS calendar days per year.
        early_dates = (
            schedule.groupby("year")["date"]
            .apply(lambda s: set(s.dropna().sort_values().unique()[:_FIRST_ROUNDS_DAYS]))
        )
        schedule["_early"] = schedule.apply(
            lambda r: r["date"] in early_dates.get(r["year"], set()), axis=1
        )

        ranked = schedule[
            schedule["_early"]
            & schedule["home_rank"].notna()
            & schedule["away_rank"].notna()
            & schedule["attendance"].notna()
            & (schedule["attendance"] > 0)
        ].copy()

        if ranked.empty:
            return pd.DataFrame(
                columns=["attendance_bucket", "bucket_order", "games", "upsets", "upset_rate"]
            )

        ranked["seed_diff"] = (ranked["home_rank"] - ranked["away_rank"]).abs()
        ranked["upset"] = (
            (ranked["seed_diff"] >= _MIN_SEED_DIFF_FOR_UPSET)
            & (
                (
                    (ranked["home_rank"] > ranked["away_rank"])
                    & (ranked["home_score"] > ranked["away_score"])
                )
                | (
                    (ranked["away_rank"] > ranked["home_rank"])
                    & (ranked["away_score"] > ranked["home_score"])
                )
            )
        )

        bin_edges = _ATTENDANCE_BUCKETS
        labels = [
            f"{_fmt_k(bin_edges[i])}–{_fmt_k(bin_edges[i + 1])}"
            for i in range(len(bin_edges) - 1)
        ]

        ranked["attendance_bucket"] = pd.cut(
            ranked["attendance"],
            bins=bin_edges,
            labels=labels,
            include_lowest=True,
        )

        grouped = (
            ranked.groupby("attendance_bucket", observed=True)
            .agg(
                games=("game_id", "count"),
                upsets=("upset", "sum"),
            )
            .reset_index()
        )
        grouped["upset_rate"] = grouped["upsets"] / grouped["games"]

        # Preserve natural bucket order for plotting
        grouped["bucket_order"] = range(len(grouped))

        return grouped[["attendance_bucket", "bucket_order", "games", "upsets", "upset_rate"]]

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="Crowd Wants Upsets",
            subtitle="Upset rate by game attendance — Round of 64 & Round of 32 only",
            figsize=(12, 7),
        )

        if results.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            return fig

        results = results.sort_values("bucket_order")
        x = range(len(results))
        bars = ax.bar(
            x,
            results["upset_rate"],
            color=COLORS["underdog"],
            alpha=0.8,
            width=0.6,
            zorder=3,
        )

        # Annotate each bar with game count
        for rect, (_, row) in zip(bars, results.iterrows()):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.004,
                f"n={int(row['games'])}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLORS["neutral"],
            )

        overall_rate = results["upsets"].sum() / results["games"].sum()
        add_threshold_line(
            ax,
            overall_rate,
            f"Overall upset rate ({overall_rate:.1%})",
            axis="y",
            color=COLORS["highlight"],
        )

        ax.set_xticks(list(x))
        ax.set_xticklabels(results["attendance_bucket"], fontsize=9)
        ax.set_xlabel("Attendance (crowd size bucket)")
        ax.set_ylabel("Upset Rate")
        ax.yaxis.set_major_formatter(
            __import__("matplotlib.ticker", fromlist=["PercentFormatter"]).PercentFormatter(1.0)
        )
        ax.set_ylim(0, results["upset_rate"].max() * 1.25)

        total_games = int(results["games"].sum())
        total_upsets = int(results["upsets"].sum())
        fig.text(
            0.13,
            0.02,
            f"n = {total_games:,} games ({total_upsets:,} upsets) · Rounds 1–2 · attendance > 0 · 2009–2025",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout()
        return fig
