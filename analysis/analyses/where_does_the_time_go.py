"""Where Does the Time Go? Real-clock vs. game-clock pace in March Madness.

For each game, join wallclock to secs_remaining_absolute.
Compute real_elapsed = wallclock - wallclock[0] and plot against
2400 - secs_remaining_absolute (game seconds elapsed).
Compute the derivative (real seconds per game second) in 30-second windows,
especially the final 2 minutes.
Aggregate across all games, segmented by final margin and by round.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from analysis.analyses._ordering import order_game_plays
from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TOTAL_SECS = 2400  # 40 minutes regulation
_BUCKET_SECS = 30   # 30-second game-clock bins

_MARGIN_BINS: list[tuple[str, int, int, str]] = [
    ("Close (1–5)",    1,  5,   COLORS["negative"]),
    ("Moderate (6–12)", 6,  12,  COLORS["highlight"]),
    ("Blowout (13+)",  13, 999, COLORS["positive"]),
]

_ROUND_ORDER = [
    "First Four",
    "Round of 64",
    "Round of 32",
    "Sweet 16",
    "Elite Eight",
    "Final Four",
    "Championship",
]

_ROUND_COLORS = [
    "#60a5fa",  # blue-400
    "#818cf8",  # indigo-400
    "#a78bfa",  # violet-400
    "#f472b6",  # pink-400
    "#fb923c",  # orange-400
    "#facc15",  # yellow-400
    "#4ade80",  # green-400
]


# ---------------------------------------------------------------------------
# Round inference
# ---------------------------------------------------------------------------

def _infer_rounds(schedule: pd.DataFrame) -> pd.DataFrame:
    """Add a 'round_name' column inferred from date/count patterns per year."""
    schedule = schedule.copy()
    schedule["round_name"] = "Unknown"

    for year, year_sched in schedule.groupby("year"):
        date_counts = year_sched.groupby("date")["game_id"].count()

        r64_dates = sorted(d for d, c in date_counts.items() if c == 16)
        first_r64 = r64_dates[0] if r64_dates else None

        date_round_map: dict[str, str] = {}
        post_r64_two_game_dates: list[str] = []

        for date, count in date_counts.items():
            date_str = str(date)
            if count == 1:
                date_round_map[date_str] = "Championship"
            elif count == 16:
                date_round_map[date_str] = "Round of 64"
            elif count == 8:
                date_round_map[date_str] = "Round of 32"
            elif count == 4:
                if first_r64 and date_str < str(first_r64):
                    date_round_map[date_str] = "First Four"
                else:
                    date_round_map[date_str] = "Sweet 16"
            elif count == 2:
                if first_r64 and date_str < str(first_r64):
                    date_round_map[date_str] = "First Four"
                else:
                    post_r64_two_game_dates.append(date_str)
            else:
                # Unusual counts (e.g., First Four rescheduled games)
                if first_r64 and date_str < str(first_r64):
                    date_round_map[date_str] = "First Four"

        # Resolve post-R64 2-game dates: all but the last → Elite Eight; last → Final Four
        sorted_two = sorted(post_r64_two_game_dates)
        for i, d in enumerate(sorted_two):
            date_round_map[d] = "Final Four" if i == len(sorted_two) - 1 else "Elite Eight"

        mask = schedule["year"] == year
        schedule.loc[mask, "round_name"] = (
            schedule.loc[mask, "date"].astype(str).map(
                lambda d, m=date_round_map: m.get(d, "Unknown")
            )
        )

    return schedule


# ---------------------------------------------------------------------------
# Per-game pace computation
# ---------------------------------------------------------------------------

def _process_game(game_plays: pd.DataFrame) -> pd.DataFrame | None:
    """Return 30-second pace buckets for one game, or None if data is thin."""
    sorted_plays = order_game_plays(game_plays)

    valid = sorted_plays[sorted_plays["wallclock"].notna()].copy()
    if len(valid) < 5:
        return None

    try:
        valid["wc_dt"] = pd.to_datetime(valid["wallclock"], utc=True)
    except Exception:
        return None

    wc0 = valid["wc_dt"].iloc[0]
    valid["real_elapsed"] = (valid["wc_dt"] - wc0).dt.total_seconds()

    valid = valid[valid["secs_remaining_absolute"].notna()].copy()
    if valid.empty:
        return None

    valid["game_secs_elapsed"] = (
        _TOTAL_SECS - valid["secs_remaining_absolute"].clip(lower=0, upper=_TOTAL_SECS)
    )
    valid["time_bucket"] = (valid["game_secs_elapsed"] // _BUCKET_SECS) * _BUCKET_SECS

    bucketed = (
        valid.groupby("time_bucket")["real_elapsed"]
        .last()
        .reset_index()
        .sort_values("time_bucket")
    )

    if len(bucketed) < 3:
        return None

    bucketed["delta_real"] = bucketed["real_elapsed"].diff()
    bucketed["delta_game"] = bucketed["time_bucket"].diff()

    bucketed = bucketed[bucketed["delta_game"] > 0].copy()
    bucketed["pace"] = bucketed["delta_real"] / bucketed["delta_game"]

    # Drop implausible values (clocks going backward, gaps from stoppages > 60s per game-sec)
    bucketed = bucketed[(bucketed["pace"] >= 0) & (bucketed["pace"] <= 60)]

    return bucketed[["time_bucket", "pace"]]


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------

def _aggregate_pace(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute median + IQR of pace grouped by (group_col, time_bucket)."""
    g = df.groupby([group_col, "time_bucket"])["pace"]
    agg = (
        g.agg(
            median_pace="median",
            q25_pace=lambda x: x.quantile(0.25),
            q75_pace=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    agg["minutes_elapsed"] = agg["time_bucket"] / 60
    return agg


# ---------------------------------------------------------------------------
# Analysis class
# ---------------------------------------------------------------------------

class WhereDoesTheTimeGo(Analysis):
    slug = "where_does_the_time_go"
    title = "Where Does the Time Go?"
    description = "How real-clock time stretches relative to game-clock in close games."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()
        schedule = data.schedule.copy()

        # Only games that have at least one wallclock timestamp (2021–2025)
        wc_game_ids = set(
            plays.loc[plays["wallclock"].notna(), "game_id"].astype(str)
        )
        wc_plays = plays[plays["game_id"].astype(str).isin(wc_game_ids)].copy()

        # Build per-game pace tables
        game_paces: list[pd.DataFrame] = []
        for game_id, game_plays in wc_plays.groupby("game_id"):
            result = _process_game(game_plays)
            if result is not None:
                result["game_id"] = str(game_id)
                game_paces.append(result)

        if not game_paces:
            self._margin_agg = pd.DataFrame()
            self._round_agg = pd.DataFrame()
            self._n_games = 0
            return pd.DataFrame()

        all_paces = pd.concat(game_paces, ignore_index=True)

        # --- Final-margin segmentation ---
        schedule["game_id"] = schedule["game_id"].astype(str)
        schedule["final_margin"] = (
            schedule["home_score"] - schedule["away_score"]
        ).abs()
        margin_map = schedule[["game_id", "final_margin"]].dropna()
        all_paces = all_paces.merge(margin_map, on="game_id", how="left")

        def _margin_label(m: float) -> str:
            for label, lo, hi, _ in _MARGIN_BINS:
                if lo <= m <= hi:
                    return label
            return "Unknown"

        all_paces["margin_bin"] = all_paces["final_margin"].apply(
            lambda m: _margin_label(m) if pd.notna(m) else "Unknown"
        )

        # --- Round inference ---
        schedule_rounds = _infer_rounds(schedule)
        round_map = schedule_rounds[["game_id", "round_name"]].dropna()
        all_paces = all_paces.merge(round_map, on="game_id", how="left")
        all_paces["round_name"] = all_paces["round_name"].fillna("Unknown")

        # --- Aggregate ---
        self._margin_agg = _aggregate_pace(
            all_paces[all_paces["margin_bin"] != "Unknown"],
            "margin_bin",
        )
        self._round_agg = _aggregate_pace(
            all_paces[all_paces["round_name"].isin(_ROUND_ORDER)],
            "round_name",
        )
        self._n_games = all_paces["game_id"].nunique()

        return self._margin_agg

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.patch.set_facecolor("#0f172a")
        fig.suptitle(
            "Where Does the Time Go?",
            fontsize=18,
            fontweight="bold",
            color="#f1f5f9",
            y=0.97,
        )
        fig.text(
            0.5,
            0.91,
            "Real-clock seconds per game-clock second — by margin and by round",
            ha="center",
            fontsize=10,
            color="#94a3b8",
        )

        self._draw_margin_panel(axes[0])
        self._draw_round_panel(axes[1])

        fig.text(
            0.13,
            0.02,
            f"n = {self._n_games:,} games with wallclock data  ·  2021–2025",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.04, 1, 0.90])
        return fig

    # ------------------------------------------------------------------
    # Panel helpers
    # ------------------------------------------------------------------

    def _draw_margin_panel(self, ax: plt.Axes) -> None:
        ax.set_facecolor("#1e293b")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.set_title("By Final Score Margin", fontsize=11, color="#94a3b8", pad=8)

        legend_handles = []
        for label, _lo, _hi, color in _MARGIN_BINS:
            subset = self._margin_agg[self._margin_agg["margin_bin"] == label]
            if subset.empty:
                continue
            subset = subset.sort_values("minutes_elapsed")
            ax.fill_between(
                subset["minutes_elapsed"],
                subset["q25_pace"],
                subset["q75_pace"],
                color=color,
                alpha=0.15,
            )
            ax.plot(
                subset["minutes_elapsed"],
                subset["median_pace"],
                color=color,
                linewidth=2.5,
                zorder=3,
            )
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=2.5, label=label)
            )

        self._add_reference_lines(ax)
        ax.set_xlabel("Game Minutes Elapsed", color="#cbd5e1")
        ax.set_ylabel("Real Seconds per Game Second", color="#cbd5e1")
        ax.set_xlim(0, 40)
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)
        ax.tick_params(colors="#94a3b8")

    def _draw_round_panel(self, ax: plt.Axes) -> None:
        ax.set_facecolor("#1e293b")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.set_title("By Tournament Round", fontsize=11, color="#94a3b8", pad=8)

        legend_handles = []
        for round_label, color in zip(_ROUND_ORDER, _ROUND_COLORS):
            subset = self._round_agg[self._round_agg["round_name"] == round_label]
            if subset.empty:
                continue
            subset = subset.sort_values("minutes_elapsed")
            ax.fill_between(
                subset["minutes_elapsed"],
                subset["q25_pace"],
                subset["q75_pace"],
                color=color,
                alpha=0.12,
            )
            ax.plot(
                subset["minutes_elapsed"],
                subset["median_pace"],
                color=color,
                linewidth=2.0,
                zorder=3,
            )
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=2.0, label=round_label)
            )

        self._add_reference_lines(ax)
        ax.set_xlabel("Game Minutes Elapsed", color="#cbd5e1")
        ax.set_ylabel("Real Seconds per Game Second", color="#cbd5e1")
        ax.set_xlim(0, 40)
        ax.legend(handles=legend_handles, loc="upper left", fontsize=9)
        ax.tick_params(colors="#94a3b8")

    @staticmethod
    def _add_reference_lines(ax: plt.Axes) -> None:
        ax.axhline(
            1.0,
            color=COLORS["neutral"],
            linewidth=1.0,
            linestyle="--",
            alpha=0.6,
            zorder=1,
        )
        ax.axvline(
            38,
            color=COLORS["highlight"],
            linewidth=1.0,
            linestyle=":",
            alpha=0.7,
            zorder=1,
        )
        # Annotations added after data is drawn so ylim is meaningful
        ylim = ax.get_ylim()
        yrange = ylim[1] - ylim[0]
        ax.text(
            0.5,
            1.0 + yrange * 0.02,
            "1:1 baseline",
            color=COLORS["neutral"],
            fontsize=7,
            va="bottom",
        )
        ax.text(
            38.15,
            ylim[0] + yrange * 0.97,
            "Final 2 min",
            color=COLORS["highlight"],
            fontsize=7,
            va="top",
        )
