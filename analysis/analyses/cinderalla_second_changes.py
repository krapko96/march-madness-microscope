"""Second-Chance Cinderellas: underdogs win by owning second chances.

The thesis: upset winners do not consistently out-shoot favorites; they
out-hustle them on the offensive glass and convert extra possessions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, create_figure

_FAMOUS_CINDERELLAS: dict[tuple[int, str], str] = {
    (2022, "401408578"): "Saint Peter's 2022",
    (2021, "401310905"): "Oral Roberts 2021",
    (2018, "401025813"): "UMBC 2018",
}

_RESULT_COLUMNS = [
    "game_id",
    "year",
    "seed_diff",
    "oreb_diff",
    "oreb_rate_diff",
    "upset",
    "result_type",
    "underdog_team",
    "favorite_team",
    "cinderella_label",
]


class CinderellaSecondChances(Analysis):
    slug = "cinderella_second_chances"
    title = "Second-Chance Cinderellas"
    description = "Underdogs win upsets by dominating offensive rebounds."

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

        missed_fga_mask = plays["shot_outcome"].eq("missed") & plays["free_throw"].fillna(False).eq(False)
        oreb_mask = plays["type_text"].eq("Offensive Rebound")

        side_metrics = (
            plays.assign(
                missed_fga=missed_fga_mask.astype(int),
                oreb=oreb_mask.astype(int),
            )
            .groupby(["game_id", "action_team"], as_index=False)
            .agg(
                missed_fga=("missed_fga", "sum"),
                oreb=("oreb", "sum"),
            )
        )

        wide = side_metrics.pivot(index="game_id", columns="action_team", values=["missed_fga", "oreb"])
        # Guarantee both sides exist after pivot, even for sparse/broken logs.
        wide = wide.reindex(
            columns=pd.MultiIndex.from_product(
                [["missed_fga", "oreb"], ["away", "home"]]
            ),
            fill_value=0,
        )
        wide = wide.fillna(0).reset_index()
        wide.columns = ["game_id", "missed_fga_away", "missed_fga_home", "oreb_away", "oreb_home"]

        merged = ranked_games.merge(wide, on="game_id", how="left")
        for col in ["missed_fga_home", "missed_fga_away", "oreb_home", "oreb_away"]:
            merged[col] = merged[col].fillna(0)

        merged["underdog_side"] = np.where(
            merged["home_rank"] > merged["away_rank"],
            "home",
            "away",
        )

        merged["favorite_side"] = np.where(merged["underdog_side"].eq("home"), "away", "home")
        merged["underdog_team"] = np.where(merged["underdog_side"].eq("home"), merged["home"], merged["away"])
        merged["favorite_team"] = np.where(merged["favorite_side"].eq("home"), merged["home"], merged["away"])
        merged["underdog_seed"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["home_rank"],
            merged["away_rank"],
        )
        merged["favorite_seed"] = np.where(
            merged["favorite_side"].eq("home"),
            merged["home_rank"],
            merged["away_rank"],
        )

        merged["underdog_oreb"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["oreb_home"],
            merged["oreb_away"],
        )
        merged["favorite_oreb"] = np.where(
            merged["favorite_side"].eq("home"),
            merged["oreb_home"],
            merged["oreb_away"],
        )
        merged["underdog_missed_fga"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["missed_fga_home"],
            merged["missed_fga_away"],
        )
        merged["favorite_missed_fga"] = np.where(
            merged["favorite_side"].eq("home"),
            merged["missed_fga_home"],
            merged["missed_fga_away"],
        )

        merged = merged[
            merged["underdog_missed_fga"].gt(0) & merged["favorite_missed_fga"].gt(0)
        ].copy()
        if merged.empty:
            return pd.DataFrame(columns=_RESULT_COLUMNS)

        merged["underdog_oreb_rate"] = merged["underdog_oreb"] / merged["underdog_missed_fga"]
        merged["favorite_oreb_rate"] = merged["favorite_oreb"] / merged["favorite_missed_fga"]
        merged["oreb_rate_diff"] = merged["underdog_oreb_rate"] - merged["favorite_oreb_rate"]
        merged["oreb_diff"] = merged["underdog_oreb"] - merged["favorite_oreb"]
        merged["seed_diff"] = merged["underdog_seed"] - merged["favorite_seed"]

        merged["underdog_score"] = np.where(
            merged["underdog_side"].eq("home"),
            merged["home_score"],
            merged["away_score"],
        )
        merged["favorite_score"] = np.where(
            merged["favorite_side"].eq("home"),
            merged["home_score"],
            merged["away_score"],
        )
        merged["upset"] = merged["underdog_score"] > merged["favorite_score"]
        merged["result_type"] = np.where(merged["upset"], "Upset", "Chalk Holds")

        merged["cinderella_label"] = merged.apply(
            lambda row: _FAMOUS_CINDERELLAS.get((int(row["year"]), str(row["game_id"])))
            if bool(row["upset"])
            else None,
            axis=1,
        )

        self._n_games = int(len(merged))
        self._n_upsets = int(merged["upset"].sum())
        self._year_min = int(merged["year"].min())
        self._year_max = int(merged["year"].max())
        self._mean_upset_diff = float(merged.loc[merged["upset"], "oreb_rate_diff"].mean())
        self._mean_chalk_diff = float(merged.loc[~merged["upset"], "oreb_rate_diff"].mean())

        return merged[_RESULT_COLUMNS].copy()

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="Second-Chance Cinderellas",
            subtitle="Seed gap vs offensive rebound rate differential (underdog - favorite)",
            figsize=(13, 8),
        )

        if results.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            add_source_note(fig)
            return fig

        chalk = results[~results["upset"]]
        upsets = results[results["upset"]]

        if not chalk.empty:
            ax.scatter(
                chalk["seed_diff"],
                chalk["oreb_rate_diff"],
                color=COLORS["favorite"],
                alpha=0.38,
                s=28,
                edgecolors="none",
                label=f"Chalk holds (n={len(chalk)})",
                zorder=2,
            )
        if not upsets.empty:
            ax.scatter(
                upsets["seed_diff"],
                upsets["oreb_rate_diff"],
                color=COLORS["underdog"],
                alpha=0.85,
                s=40,
                edgecolors="none",
                label=f"Upsets (n={len(upsets)})",
                zorder=3,
            )

        ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1.1, alpha=0.9, zorder=1)

        if len(results) >= 2:
            x = results["seed_diff"].to_numpy(dtype=float)
            y = results["oreb_rate_diff"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x, y, deg=1)
            xline = np.linspace(float(x.min()), float(x.max()), 100)
            yline = slope * xline + intercept
            ax.plot(
                xline,
                yline,
                color=COLORS["highlight"],
                linewidth=1.8,
                alpha=0.85,
                label="Trend",
                zorder=4,
            )

        label_offsets: dict[str, tuple[float, float]] = {
            "Saint Peter's 2022": (0.20, 0.030),
            "Oral Roberts 2021": (0.20, 0.016),
            "UMBC 2018": (0.20, -0.028),
        }
        labeled = results[results["cinderella_label"].notna()]
        for _, row in labeled.iterrows():
            label = str(row["cinderella_label"])
            dx, dy = label_offsets.get(label, (0.20, 0.020))
            ax.annotate(
                label,
                xy=(row["seed_diff"], row["oreb_rate_diff"]),
                xytext=(row["seed_diff"] + dx, row["oreb_rate_diff"] + dy),
                fontsize=9,
                color=COLORS["highlight"],
                arrowprops=dict(arrowstyle="->", color=COLORS["highlight"], lw=1.1),
            )

        ax.set_xlabel("Seed Differential (underdog seed - favorite seed)")
        ax.set_ylabel("Offensive Rebound Rate Differential")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlim(max(0.5, results["seed_diff"].min() - 0.5), results["seed_diff"].max() + 0.7)
        y_min = float(results["oreb_rate_diff"].min())
        y_max = float(results["oreb_rate_diff"].max())
        y_pad = max(0.03, (y_max - y_min) * 0.1)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.legend(loc="upper left")

        fig.text(
            0.13,
            0.02,
            (
                f"n = {self._n_games:,} seeded games ({self._n_upsets:,} upsets) "
                f"· mean ORB rate diff: upsets {self._mean_upset_diff:+.1%}, chalk {self._mean_chalk_diff:+.1%} "
                f"· {self._year_min}–{self._year_max}"
            ),
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
        return fig
