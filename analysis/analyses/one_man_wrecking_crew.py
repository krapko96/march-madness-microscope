"""One-Man Wrecking Crew: Does leaning on a single scorer help or hurt?

For every team-game, calculates the top scorer's share of total team points.
Bins that share into 5-percentage-point buckets and plots win rate vs. dominance
level — one line for favorites, one for underdogs.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, add_threshold_line, create_figure

_BIN_WIDTH = 5  # percentage points per bucket
_MIN_TEAM_POINTS = 20  # filter out garbage/incomplete games
_MIN_BUCKET_GAMES = 5  # minimum games per bucket to plot a line

_MEGA_FAV_MIN = 10   # seed diff threshold for "Mega Fav"
_CINDERELLA_MIN = 10  # seed diff threshold for "Cinderella"


def _top_scorer_pct(game_plays: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (game_id, action_team) with top-scorer share of points.

    Only considers scoring plays with a non-null shooter.
    """
    scoring = game_plays[
        game_plays["scoring_play"].fillna(False)
        & game_plays["shooter"].notna()
    ].copy()

    if scoring.empty:
        return pd.DataFrame(columns=["game_id", "action_team", "top_scorer_pct", "team_total"])

    player_pts = (
        scoring.groupby(["game_id", "action_team", "shooter"])["score_value"]
        .sum()
        .reset_index()
        .rename(columns={"score_value": "player_pts"})
    )

    team_totals = (
        player_pts.groupby(["game_id", "action_team"])["player_pts"]
        .sum()
        .reset_index()
        .rename(columns={"player_pts": "team_total"})
    )

    top_scorers = (
        player_pts.loc[player_pts.groupby(["game_id", "action_team"])["player_pts"].idxmax()]
        .rename(columns={"player_pts": "top_pts"})
    )

    merged = top_scorers.merge(team_totals, on=["game_id", "action_team"])
    merged["top_scorer_pct"] = merged["top_pts"] / merged["team_total"] * 100
    return merged[["game_id", "action_team", "top_scorer_pct", "team_total"]]


class OneManWreckingCrew(Analysis):
    slug = "one_man_wrecking_crew"
    title = "One-Man Wrecking Crew"
    description = "Does leaning on a single scorer help or hurt favorites vs. underdogs?"

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        schedule = data.schedule.copy()
        plays = data.plays.copy()

        schedule["game_id"] = schedule["game_id"].astype(str)
        plays["game_id"] = plays["game_id"].astype(str)

        # Keep only seeded match-ups
        schedule = schedule[
            schedule["home_rank"].notna() & schedule["away_rank"].notna()
        ].copy()

        schedule["fav_is_home"] = schedule["home_rank"] < schedule["away_rank"]
        schedule["seed_diff"] = (schedule["home_rank"] - schedule["away_rank"]).abs().astype(int)

        # Compute top-scorer share for every team in every game
        game_ids = set(schedule["game_id"])
        relevant_plays = plays[plays["game_id"].isin(game_ids)]
        top_pct_df = _top_scorer_pct(relevant_plays)

        # Merge team-side stats with schedule metadata
        merged = top_pct_df.merge(schedule, on="game_id", how="inner")

        # Filter out games with too few attributed points (data quality)
        merged = merged[merged["team_total"] >= _MIN_TEAM_POINTS].copy()

        # Determine is_favorite and won for this specific team side
        merged["is_favorite"] = (
            ((merged["action_team"] == "home") & merged["fav_is_home"])
            | ((merged["action_team"] == "away") & ~merged["fav_is_home"])
        )

        home_won = merged["home_score"] > merged["away_score"]
        merged["won"] = (
            ((merged["action_team"] == "home") & home_won)
            | ((merged["action_team"] == "away") & ~home_won)
        )

        merged["is_mega_fav"] = merged["is_favorite"] & (merged["seed_diff"] >= _MEGA_FAV_MIN)
        merged["is_cinderella"] = ~merged["is_favorite"] & (merged["seed_diff"] >= _CINDERELLA_MIN)

        return merged[["game_id", "action_team", "top_scorer_pct", "is_favorite", "won", "seed_diff", "is_mega_fav", "is_cinderella"]].dropna()

    def plot(self, results: pd.DataFrame) -> Figure:
        from matplotlib.ticker import PercentFormatter

        fig, ax = create_figure(
            title="One-Man Wrecking Crew",
            subtitle="Win rate by top scorer's share of team points — by seed-gap tier",
            figsize=(14, 8),
        )

        # Bin top_scorer_pct into 5-point buckets (e.g. 15→20, 20→25, …, 50+)
        max_pct = results["top_scorer_pct"].max()
        bin_edges = list(range(10, 60, _BIN_WIDTH)) + [max(65, int(max_pct) + 5)]
        bin_labels = [
            f"{bin_edges[i]}–{bin_edges[i+1]}%" if bin_edges[i+1] < 65
            else f"{bin_edges[i]}%+"
            for i in range(len(bin_edges) - 1)
        ]
        bin_mids = [(bin_edges[i] + bin_edges[i+1]) / 2 for i in range(len(bin_edges) - 1)]

        results = results.copy()
        results["bucket_mid"] = pd.cut(
            results["top_scorer_pct"],
            bins=bin_edges,
            labels=bin_mids,
            include_lowest=True,
        ).astype(float)

        def _plot_line(df: pd.DataFrame, color: str, label: str, linestyle: str,
                       linewidth: float, zorder: int, annotate: bool) -> Line2D | None:
            agg = (
                df.groupby("bucket_mid", observed=True)
                .agg(games=("won", "count"), wins=("won", "sum"))
                .reset_index()
            )
            agg = agg[agg["games"] >= _MIN_BUCKET_GAMES].copy()
            if agg.empty:
                return None
            agg["win_rate"] = agg["wins"] / agg["games"]

            ax.plot(
                agg["bucket_mid"],
                agg["win_rate"],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                marker="o",
                markersize=5,
                zorder=zorder,
                label=label,
                alpha=0.9,
            )

            if annotate:
                for _, row in agg.iterrows():
                    ax.text(
                        row["bucket_mid"],
                        row["win_rate"] + 0.012,
                        f"n={int(row['games'])}",
                        ha="center",
                        fontsize=6,
                        color=color,
                        alpha=0.7,
                    )

            return Line2D([0], [0], color=color, linewidth=linewidth, linestyle=linestyle,
                          marker="o", markersize=4, label=label)

        legend_handles: list[Line2D] = []

        for df, color, label, linestyle, lw, zorder in [
            (results,                              COLORS["neutral"],  "All teams",        "--", 1.8, 2),
            (results[results["is_mega_fav"]],      "#818cf8",          "Mega Fav (10+)",   "-",  2.5, 4),
            (results[results["is_cinderella"]],    "#fb923c",          "Cinderella (10+)", "-",  2.5, 4),
        ]:
            handle = _plot_line(df, color, label, linestyle, lw, zorder, True)
            if handle:
                legend_handles.append(handle)

        add_threshold_line(ax, 0.5, "50% win rate", axis="y", color=COLORS["neutral"])

        ax.set_xlabel("Top Scorer's Share of Team Points")
        ax.set_ylabel("Win Rate")
        ax.set_xlim(bin_edges[0] - 2, bin_edges[-1] + 2)
        ax.set_xticks(bin_mids)
        ax.set_xticklabels(bin_labels, fontsize=8, rotation=15, ha="right")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)

        ax.legend(handles=legend_handles, loc="upper right", ncol=1, fontsize=9,
                  handlelength=1.8, handletextpad=0.6)

        n_teams = len(results)
        n_games = results["game_id"].nunique()
        fig.tight_layout(rect=[0, 0.05, 1, 0.95])
        fig.text(
            0.13,
            0.01,
            f"n = {n_teams:,} team-games across {n_games:,} games · min {_MIN_TEAM_POINTS} pts attributed · 2009–2025",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        return fig
