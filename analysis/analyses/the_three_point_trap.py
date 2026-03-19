"""The Cinderella Three: do underdogs that shoot more threes pull more upsets?

The thesis: upset winners lean on the three-point shot as an equalizer —
converting a high-variance attack into an upset weapon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, add_threshold_line, create_figure

_THREE_PT_BINS = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 1.0]
_THREE_PT_LABELS = ["<20%", "20–25%", "25–30%", "30–35%", "35–40%", "40–45%", "45%+"]

_RESULT_COLUMNS = [
    "game_id",
    "year",
    "underdog_team",
    "favorite_team",
    "seed_diff",
    "three_pt_rate",
    "upset",
]


class TheThreePointTrap(Analysis):
    slug = "the_three_point_trap"
    title = "The Cinderella Three"
    description = "Underdogs that shoot more threes tend to pull more upsets."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        schedule = data.schedule.copy()
        plays = data.plays.copy()

        ranked_games = schedule[
            schedule["home_rank"].notna()
            & schedule["away_rank"].notna()
            & schedule["home_score"].notna()
            & schedule["away_score"].notna()
            & schedule["home_rank"].ne(schedule["away_rank"])
        ][
            [
                "game_id",
                "year",
                "home",
                "away",
                "home_rank",
                "away_rank",
                "home_score",
                "away_score",
            ]
        ].copy()

        if ranked_games.empty:
            return pd.DataFrame(columns=_RESULT_COLUMNS)

        game_ids = set(ranked_games["game_id"].astype(str))
        plays = plays[
            plays["game_id"].astype(str).isin(game_ids)
            & plays["action_team"].isin(["home", "away"])
        ].copy()

        if plays.empty:
            return pd.DataFrame(columns=_RESULT_COLUMNS)

        fga_mask = plays["shot_outcome"].notna() & plays["free_throw"].fillna(False).eq(False)
        three_pt_mask = fga_mask & plays["three_pt"].fillna(False).eq(True)

        side_metrics = (
            plays.assign(
                fga=fga_mask.astype(int),
                three_pt_attempt=three_pt_mask.astype(int),
            )
            .groupby(["game_id", "action_team"], as_index=False)
            .agg(
                fga=("fga", "sum"),
                three_pt_attempt=("three_pt_attempt", "sum"),
            )
        )

        wide = side_metrics.pivot(index="game_id", columns="action_team", values=["fga", "three_pt_attempt"])
        wide = wide.reindex(
            columns=pd.MultiIndex.from_product(
                [["fga", "three_pt_attempt"], ["away", "home"]]
            ),
            fill_value=0,
        )
        wide = wide.fillna(0).reset_index()
        wide.columns = ["game_id", "fga_away", "fga_home", "tpa_away", "tpa_home"]

        merged = ranked_games.merge(wide, on="game_id", how="left")
        for col in ["fga_home", "fga_away", "tpa_home", "tpa_away"]:
            merged[col] = merged[col].fillna(0)

        merged["underdog_side"] = np.where(
            merged["home_rank"] > merged["away_rank"],
            "home",
            "away",
        )

        merged["underdog_team"] = np.where(merged["underdog_side"].eq("home"), merged["home"], merged["away"])
        merged["favorite_team"] = np.where(merged["underdog_side"].eq("home"), merged["away"], merged["home"])
        merged["underdog_seed"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["home_rank"],
            merged["away_rank"],
        )
        merged["favorite_seed"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["away_rank"],
            merged["home_rank"],
        )
        merged["underdog_fga"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["fga_home"],
            merged["fga_away"],
        )
        merged["underdog_tpa"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["tpa_home"],
            merged["tpa_away"],
        )

        merged = merged[merged["underdog_fga"].gt(0)].copy()
        if merged.empty:
            return pd.DataFrame(columns=_RESULT_COLUMNS)

        merged["three_pt_rate"] = merged["underdog_tpa"] / merged["underdog_fga"]
        merged["seed_diff"] = merged["underdog_seed"] - merged["favorite_seed"]

        merged["underdog_score"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["home_score"],
            merged["away_score"],
        )
        merged["favorite_score"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["away_score"],
            merged["home_score"],
        )
        merged["upset"] = merged["underdog_score"] > merged["favorite_score"]

        self._n_games = int(len(merged))
        self._n_upsets = int(merged["upset"].sum())
        self._overall_upset_rate = self._n_upsets / self._n_games
        self._year_min = int(merged["year"].min())
        self._year_max = int(merged["year"].max())

        return merged[_RESULT_COLUMNS].copy()

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(figsize=(12, 7))

        if results.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            add_source_note(fig)
            return fig

        results = results.copy()
        results["rate_bin"] = pd.cut(
            results["three_pt_rate"],
            bins=_THREE_PT_BINS,
            labels=_THREE_PT_LABELS,
            include_lowest=True,
        )

        grouped = (
            results.groupby("rate_bin", observed=True)
            .agg(games=("game_id", "count"), upsets=("upset", "sum"))
            .reset_index()
        )
        grouped["upset_rate"] = grouped["upsets"] / grouped["games"]

        x = range(len(grouped))
        bars = ax.bar(
            x,
            grouped["upset_rate"],
            color=COLORS["underdog"],
            alpha=0.82,
            width=0.6,
            zorder=3,
        )

        for rect, (_, row) in zip(bars, grouped.iterrows()):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.005,
                f"n={int(row['games'])}",
                ha="center",
                va="bottom",
                fontsize=12,
                color=COLORS["neutral"],
            )

        add_threshold_line(
            ax,
            self._overall_upset_rate,
            f"Overall upset rate ({self._overall_upset_rate:.1%})",
        )

        ax.set_xticks(list(x))
        ax.set_xticklabels(_THREE_PT_LABELS)
        ax.set_xlabel("Underdog 3-Point Attempt Rate (3PA / FGA)")
        ax.set_ylabel("Upset Win Rate")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, grouped["upset_rate"].max() * 1.35)

        fig.text(
            0.01,
            0.01,
            (
                f"n = {self._n_games:,} seeded games ({self._n_upsets:,} upsets) "
                f"· overall upset rate {self._overall_upset_rate:.1%} "
                f"· {self._year_min}–{self._year_max}"
            ),
            fontsize=12,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.03, 1, 1.0])
        return fig
