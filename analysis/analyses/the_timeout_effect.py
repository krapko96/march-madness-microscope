"""The Timeout Effect: does a timeout improve shot quality?

Compare field-goal percentage on the first field-goal attempt directly after a
timeout versus all other field-goal attempts in the final two minutes.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from analysis.analyses._ordering import order_game_plays
from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, create_figure

_MAX_SECS_REMAINING = 120  # final two minutes
_TIMEOUT_TYPES = {"ShortTimeOut", "OfficialTVTimeOut"}
_FG_OUTCOMES = {"made", "missed"}


class TimeoutEffect(Analysis):
    slug = "the_timeout_effect"
    title = "The Timeout Effect"
    description = "Does a timeout improve field-goal percentage in the final 2:00?"

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()
        plays["game_id"] = plays["game_id"].astype(str)

        all_rows: list[dict] = []

        for _, game_plays in plays.groupby("game_id"):
            ordered = order_game_plays(game_plays)
            late = ordered[
                ordered["secs_remaining_absolute"].notna()
                & (ordered["secs_remaining_absolute"] <= _MAX_SECS_REMAINING)
            ]
            if late.empty:
                continue

            pending_post_timeout_shot = False

            for _, play in late.iterrows():
                play_type = play.get("type_text")
                if play_type in _TIMEOUT_TYPES:
                    # Multiple consecutive timeouts still map to one next FG attempt.
                    pending_post_timeout_shot = True
                    continue

                shot_outcome = play.get("shot_outcome")
                if shot_outcome not in _FG_OUTCOMES:
                    continue

                if bool(play.get("free_throw", False)):
                    continue

                all_rows.append(
                    {
                        "group": "post_timeout" if pending_post_timeout_shot else "other",
                        "made": shot_outcome == "made",
                    }
                )
                pending_post_timeout_shot = False

        return pd.DataFrame(all_rows, columns=["group", "made"])

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(figsize=(12, 7))
        if results.empty:
            ax.text(0.5, 0.5, "No field-goal attempts found", ha="center", va="center", transform=ax.transAxes)
            add_source_note(fig)
            return fig

        group_order = ["post_timeout", "other"]
        agg = (
            results.groupby("group", as_index=True)["made"]
            .agg(attempts="count", fg_pct="mean")
            .reindex(group_order)
        )
        agg["attempts"] = agg["attempts"].fillna(0).astype(int)
        plot_vals = agg["fg_pct"].fillna(0.0)

        labels = ["After Timeout", "Rest of Last 2 Min"]
        colors = [COLORS["underdog"], COLORS["neutral"]]
        bars = ax.bar(labels, plot_vals, color=colors, width=0.6, zorder=3)

        for i, bar in enumerate(bars):
            attempts = int(agg["attempts"].iloc[i])
            fg_pct = agg["fg_pct"].iloc[i]
            label = "n=0" if pd.isna(fg_pct) else f"{fg_pct:.1%}\n(n={attempts:,})"
            y = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y + 0.015,
                label,
                ha="center",
                va="bottom",
                fontsize=13,
            )

        max_pct = float(plot_vals.max())
        y_max = min(1.0, max(0.55, max_pct + 0.12))
        ax.set_ylim(0, y_max)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylabel("Field Goal Percentage")
        ax.set_xlabel("Shot context in final 2:00")
        post_n = int(agg.loc["post_timeout", "attempts"]) if "post_timeout" in agg.index else 0
        other_n = int(agg.loc["other", "attempts"]) if "other" in agg.index else 0
        fig.text(
            0.01,
            0.01,
            (
                "Final 2:00 of games · "
                f"After-timeout attempts n={post_n:,} · "
                f"Other attempts n={other_n:,} · NCAA Tournament"
            ),
            fontsize=12,
            color=COLORS["neutral"],
        )

        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.03, 1, 1.0])
        return fig
