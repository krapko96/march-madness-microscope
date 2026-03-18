"""First to 20 Wins?

Calculate the win rate for the team that reaches each scoring milestone first.
At what point does getting there first become nearly deterministic?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from analysis.base import Analysis
from analysis.analyses._ordering import order_game_plays
from analysis.data_loader import TournamentData
from analysis.plotting import (
    COLORS,
    add_source_note,
    add_threshold_line,
    create_figure,
)

_MILESTONES = [10, 15, 20, 25, 30, 35, 40, 45, 50]
_NEARLY_DETERMINISTIC_RATE = 0.90


class FirstTo20Wins(Analysis):
    slug = "first_to_20_wins"
    title = "First to 20 Wins?"
    description = "How predictive is scoring first to key point milestones?"

    def _winner_map(self, schedule: pd.DataFrame) -> dict[str, str]:
        """Map each game_id to the winning side ("home"/"away")."""
        ranked = schedule.dropna(subset=["home_score", "away_score"]).copy()
        ranked["winner_side"] = np.where(
            ranked["home_score"] > ranked["away_score"],
            "home",
            np.where(ranked["away_score"] > ranked["home_score"], "away", pd.NA),
        )
        ranked = ranked.dropna(subset=["winner_side"])
        return dict(zip(ranked["game_id"], ranked["winner_side"], strict=False))

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        schedule = data.schedule.copy()
        plays = data.plays.copy()

        schedule["game_id"] = schedule["game_id"].astype(str)
        plays["game_id"] = plays["game_id"].astype(str)

        winners = self._winner_map(schedule)
        if not winners:
            return pd.DataFrame(columns=["milestone", "games", "wins", "win_rate"])

        play_cols = ["game_id", "play_id", "home_score", "away_score"]
        if "half" in plays.columns:
            play_cols.append("half")
        if "secs_remaining" in plays.columns:
            play_cols.append("secs_remaining")
        plays = plays[play_cols].dropna(subset=["home_score", "away_score"]).copy()
        plays = plays[plays["game_id"].isin(winners)]

        records: list[dict[str, int]] = []
        for game_id, game_plays in plays.groupby("game_id", sort=False):
            winner_side = winners.get(game_id)
            if winner_side is None:
                continue

            game_plays = order_game_plays(game_plays)
            prev_home = game_plays["home_score"].shift(1)
            prev_away = game_plays["away_score"].shift(1)

            for milestone in _MILESTONES:
                reached = game_plays[
                    (game_plays["home_score"] >= milestone)
                    | (game_plays["away_score"] >= milestone)
                ]
                if reached.empty:
                    continue

                first_idx = int(reached.index[0])
                first_reached = game_plays.loc[first_idx]
                prev_home_score = prev_home.loc[first_idx]
                prev_away_score = prev_away.loc[first_idx]

                home_reached = first_reached["home_score"] >= milestone
                away_reached = first_reached["away_score"] >= milestone
                home_crossed = home_reached and (
                    pd.isna(prev_home_score) or prev_home_score < milestone
                )
                away_crossed = away_reached and (
                    pd.isna(prev_away_score) or prev_away_score < milestone
                )

                first_side: str | None = None
                if home_crossed and not away_crossed:
                    first_side = "home"
                elif away_crossed and not home_crossed:
                    first_side = "away"
                elif home_reached and not away_reached:
                    first_side = "home"
                elif away_reached and not home_reached:
                    first_side = "away"

                if first_side is None:
                    continue

                records.append(
                    {
                        "milestone": milestone,
                        "won": int(first_side == winner_side),
                    }
                )

        if not records:
            return pd.DataFrame(columns=["milestone", "games", "wins", "win_rate"])

        agg = (
            pd.DataFrame(records)
            .groupby("milestone", as_index=False)
            .agg(games=("won", "count"), wins=("won", "sum"))
        )
        agg = agg.set_index("milestone").reindex(_MILESTONES).reset_index()
        agg["games"] = agg["games"].fillna(0).astype(int)
        agg["wins"] = agg["wins"].fillna(0).astype(int)
        agg["win_rate"] = np.where(agg["games"] > 0, agg["wins"] / agg["games"], np.nan)

        self._years = (
            int(schedule["year"].min()) if "year" in schedule.columns else None,
            int(schedule["year"].max()) if "year" in schedule.columns else None,
        )
        # Min/max games across milestones (lower milestones have more qualifying
        # games than higher ones; footer shows the range rather than a fixed count).
        self._games_min = int(agg["games"].min())
        self._games_max = int(agg["games"].max())
        return agg

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="First to 20 Wins?",
            subtitle="Win rate for the team that reaches each point milestone first",
            figsize=(12, 7),
        )

        if results.empty or (results["games"] > 0).sum() == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            return fig

        plotted = results[results["games"] > 0].copy()
        ax.plot(
            plotted["milestone"],
            plotted["win_rate"],
            color=COLORS["positive"],
            marker="o",
            markersize=6,
            linewidth=2.5,
            zorder=3,
        )

        for _, row in plotted.iterrows():
            ax.text(
                row["milestone"],
                row["win_rate"] + 0.01,
                f"n={int(row['games'])}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=COLORS["neutral"],
            )

        add_threshold_line(
            ax,
            0.50,
            "Coin flip (50%)",
            axis="y",
            color=COLORS["highlight"],
        )

        deterministic = plotted[plotted["win_rate"] >= _NEARLY_DETERMINISTIC_RATE]
        if not deterministic.empty:
            row = deterministic.iloc[0]
            ax.annotate(
                f"~Deterministic by {int(row['milestone'])} ({row['win_rate']:.1%})",
                xy=(float(row["milestone"]), float(row["win_rate"])),
                xytext=(12, 12),
                textcoords="offset points",
                fontsize=9,
                color=COLORS["highlight"],
                arrowprops=dict(arrowstyle="->", color=COLORS["highlight"], lw=1.2),
            )

        ax.set_xlabel("Scoring milestone reached first")
        ax.set_ylabel("Win rate")
        ax.set_xticks(_MILESTONES)
        ax.set_ylim(0.5, 1.01)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))

        years = getattr(self, "_years", (None, None))
        if years[0] is not None and years[1] is not None:
            year_text = f"{years[0]}–{years[1]}"
        else:
            year_text = "all years"

        games_min = getattr(self, "_games_min", 0)
        games_max = getattr(self, "_games_max", 0)
        games_text = (
            f"{games_min:,}–{games_max:,} games per milestone"
            if games_min != games_max
            else f"{games_max:,} games"
        )
        fig.text(
            0.13,
            0.02,
            f"n = {games_text} · Milestones 10–50 · {year_text}",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout()
        return fig