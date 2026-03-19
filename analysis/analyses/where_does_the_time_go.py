"""Where Does the Time Go? Real-clock vs. game-clock timing in March Madness.

For each game, join wallclock to secs_remaining_absolute.
Compute real_elapsed = wallclock - wallclock[0] and plot against
2400 - secs_remaining_absolute (game seconds elapsed).
Bucket each game into 30-second game-clock windows and track cumulative
real seconds elapsed at each bucket.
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
_HALFTIME_MINS = 15

_MARGIN_BINS: list[tuple[str, int, int, str]] = [
    ("Close (1–5)",    1,  5,   COLORS["negative"]),
    ("Moderate (6–12)", 6,  12,  COLORS["highlight"]),
    ("Blowout (13+)",  13, 999, COLORS["positive"]),
]

# ---------------------------------------------------------------------------
# Per-game elapsed-time computation
# ---------------------------------------------------------------------------

def _process_game(game_plays: pd.DataFrame) -> pd.DataFrame | None:
    """Return 30-second elapsed-time buckets for one game, or None if data is thin."""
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

    return bucketed[["time_bucket", "real_elapsed"]]


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------

def _aggregate_elapsed(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute median + IQR of elapsed real seconds by (group_col, time_bucket)."""
    g = df.groupby([group_col, "time_bucket"])["real_elapsed"]
    agg = (
        g.agg(
            median_elapsed="median",
            q25_elapsed=lambda x: x.quantile(0.25),
            q75_elapsed=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    agg["minutes_elapsed"] = agg["time_bucket"] / 60
    agg["median_real_minutes"] = agg["median_elapsed"] / 60
    agg["q25_real_minutes"] = agg["q25_elapsed"] / 60
    agg["q75_real_minutes"] = agg["q75_elapsed"] / 60
    return agg


# ---------------------------------------------------------------------------
# Analysis class
# ---------------------------------------------------------------------------

class WhereDoesTheTimeGo(Analysis):
    slug = "where_does_the_time_go"
    title = "Where Does the Time Go?"
    description = "How real-clock time accumulates relative to game-clock in close games."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()
        schedule = data.schedule.copy()

        # Only games that have at least one wallclock timestamp (2021–2025)
        wc_game_ids = set(
            plays.loc[plays["wallclock"].notna(), "game_id"].astype(str)
        )
        wc_plays = plays[plays["game_id"].astype(str).isin(wc_game_ids)].copy()

        # Build per-game elapsed-time tables
        game_elapsed: list[pd.DataFrame] = []
        for game_id, game_plays in wc_plays.groupby("game_id"):
            result = _process_game(game_plays)
            if result is not None:
                result["game_id"] = str(game_id)
                game_elapsed.append(result)

        if not game_elapsed:
            self._margin_agg = pd.DataFrame()
            self._n_games = 0
            return pd.DataFrame()

        all_elapsed = pd.concat(game_elapsed, ignore_index=True)

        # --- Final-margin segmentation ---
        schedule["game_id"] = schedule["game_id"].astype(str)
        schedule["final_margin"] = (
            schedule["home_score"] - schedule["away_score"]
        ).abs()
        margin_map = schedule[["game_id", "final_margin"]].dropna()
        all_elapsed = all_elapsed.merge(margin_map, on="game_id", how="left")

        def _margin_label(m: float) -> str:
            for label, lo, hi, _ in _MARGIN_BINS:
                if lo <= m <= hi:
                    return label
            return "Unknown"

        all_elapsed["margin_bin"] = all_elapsed["final_margin"].apply(
            lambda m: _margin_label(m) if pd.notna(m) else "Unknown"
        )

        # --- Aggregate ---
        self._margin_agg = _aggregate_elapsed(
            all_elapsed[all_elapsed["margin_bin"] != "Unknown"],
            "margin_bin",
        )
        self._n_games = all_elapsed["game_id"].nunique()

        # --- Headline stat: average total real minutes per game ---
        per_game_total = all_elapsed.groupby("game_id")["real_elapsed"].max()
        self._avg_total_real_minutes = float(per_game_total.mean() / 60)

        return self._margin_agg

    def plot(self, results: pd.DataFrame) -> Figure:
        fig = plt.figure(figsize=(10, 10))
        fig.patch.set_facecolor("#0f172a")

        ax_left = fig.add_subplot(1, 1, 1)

        self._draw_margin_panel(ax_left)

        fig.text(
            0.01,
            0.01,
            f"n = {self._n_games:,} games with wallclock data  ·  2021–2025",
            fontsize=12,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.03, 1, 1.0])
        return fig

    # ------------------------------------------------------------------
    # Panel helpers
    # ------------------------------------------------------------------

    def _draw_margin_panel(self, ax: plt.Axes) -> None:
        ax.set_facecolor("#1e293b")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        legend_handles = []
        for label, _lo, _hi, color in _MARGIN_BINS:
            subset = self._margin_agg[self._margin_agg["margin_bin"] == label]
            if subset.empty:
                continue
            subset = subset.sort_values("minutes_elapsed")
            ax.plot(
                subset["minutes_elapsed"],
                subset["median_real_minutes"],
                color=color,
                linewidth=2.5,
                zorder=3,
            )
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=2.5, label=label)
            )

        # Zoom to final 5 minutes and enforce 100+ real minutes on y-axis
        ax.set_xlim(35, 40)
        _, ymax = ax.get_ylim()
        ax.set_ylim(100, max(ymax, 100))

        # "Final 2 min" marker
        ax.axvline(38, color=COLORS["highlight"], linewidth=1.0, linestyle=":", alpha=0.7, zorder=1)
        ylim = ax.get_ylim()
        ax.text(
            38.05, ylim[0] + (ylim[1] - ylim[0]) * 0.97,
            "Final 2 min",
            color=COLORS["highlight"], fontsize=11, va="top",
        )

        ax.set_xlabel("Game Minutes Elapsed", color="#cbd5e1")
        ax.set_ylabel("Real Minutes Elapsed", color="#cbd5e1")
        ax.legend(handles=legend_handles, loc="upper left")
        ax.tick_params(colors="#94a3b8")

