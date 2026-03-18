"""The Timeout Effect: Do timeouts actually stop runs?

Event-study chart comparing the scoring trajectory around timeouts called
during opponent scoring runs vs. a control group (similar runs where no
timeout was called). Filtered to the final 5 minutes when timeouts are
strategic and momentum matters most.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from analysis.analyses._ordering import order_game_plays
from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note, create_figure

_MIN_RUN_LENGTH = 2  # consecutive baskets to qualify as a scoring run
_WINDOW_BEFORE = 2   # baskets to show before anchor (the run itself)
_WINDOW_AFTER = 5    # baskets to track after anchor
_MAX_SECS_REMAINING = 300  # only runs starting with ≤5 minutes left


def _find_events(game_plays: pd.DataFrame) -> list[dict]:
    """Walk a single game's plays and extract timeout and control events.

    Only considers scoring runs that begin with ≤5 minutes remaining.
    """
    sorted_plays = order_game_plays(game_plays)

    scoring_mask = sorted_plays["scoring_play"].fillna(False)
    scoring_rows = sorted_plays[scoring_mask]
    scoring_list = list(
        zip(
            scoring_rows.index,
            scoring_rows["action_team"],
            scoring_rows["secs_remaining_absolute"],
            strict=False,
        )
    )
    if len(scoring_list) < _MIN_RUN_LENGTH + _WINDOW_AFTER:
        return []

    all_plays = sorted_plays[["type_text", "action_team"]].copy()

    events: list[dict] = []
    used_anchors: set[int] = set()

    run_team: str | None = None
    run_start_idx = 0

    for i, (play_idx, team, secs_rem) in enumerate(scoring_list):
        if team != run_team:
            run_team = team
            run_start_idx = i
            continue

        run_len = i - run_start_idx + 1
        if run_len != _MIN_RUN_LENGTH + 1:
            continue

        # Check that the run started in the final 5 minutes
        _, _, run_start_secs = scoring_list[run_start_idx]
        if pd.isna(run_start_secs) or run_start_secs > _MAX_SECS_REMAINING:
            continue

        anchor_idx = i
        if anchor_idx in used_anchors:
            continue
        used_anchors.add(anchor_idx)

        prev_idx = int(scoring_list[i - 1][0])
        curr_idx = int(play_idx)
        timeouts_between = all_plays[
            (all_plays.index > prev_idx)
            & (all_plays.index < curr_idx)
            & (all_plays["type_text"] == "ShortTimeOut")
            & (all_plays["action_team"] != run_team)
        ]

        event_type = "timeout" if not timeouts_between.empty else "control"
        events.append(
            {
                "event_type": event_type,
                "running_team": run_team,
                "anchor_idx": anchor_idx,
                "scoring_list": [(idx, team) for idx, team, _ in scoring_list],
            }
        )

    return events


def _extract_window(event: dict) -> list[dict]:
    """For one event, extract the baskets in a window around the anchor."""
    anchor = event["anchor_idx"]
    scoring_list = event["scoring_list"]
    running_team = event["running_team"]
    event_type = event["event_type"]

    rows = []
    for offset in range(-_WINDOW_BEFORE, _WINDOW_AFTER + 1):
        if offset == 0:
            continue
        idx = anchor + offset
        if 0 <= idx < len(scoring_list):
            _, team = scoring_list[idx]
            rows.append(
                {
                    "event_type": event_type,
                    "offset": offset,
                    "is_scoring_team": team == running_team,
                }
            )
    return rows


class TimeoutEffect(Analysis):
    slug = "the_timeout_effect"
    title = "The Timeout Effect"
    description = "Do timeouts actually stop scoring runs?"

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()
        plays["game_id"] = plays["game_id"].astype(str)

        all_rows: list[dict] = []
        n_timeout = 0
        n_control = 0
        event_id = 0

        for _, game_plays in plays.groupby("game_id"):
            events = _find_events(game_plays)
            for event in events:
                window_rows = _extract_window(event)
                if len(window_rows) < _WINDOW_AFTER:
                    continue
                for row in window_rows:
                    row["event_id"] = event_id
                    all_rows.append(row)
                if event["event_type"] == "timeout":
                    n_timeout += 1
                else:
                    n_control += 1
                event_id += 1

        self._n_timeout_events = n_timeout
        self._n_control_events = n_control

        return pd.DataFrame(all_rows)

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="The Timeout Effect",
            subtitle=(
                "Does calling timeout stop a scoring run?"
                "  (final 5 minutes only)"
            ),
            figsize=(12, 7),
        )

        for event_type, color, label in [
            ("timeout", COLORS["underdog"], f"Timeout called (n={self._n_timeout_events:,})"),
            ("control", COLORS["neutral"], f"No timeout (n={self._n_control_events:,})"),
        ]:
            subset = results[results["event_type"] == event_type]
            agg = (
                subset.groupby("offset")["is_scoring_team"]
                .mean()
                .reset_index()
                .sort_values("offset")
            )
            ax.plot(
                agg["offset"],
                agg["is_scoring_team"],
                color=color,
                linewidth=2.5,
                marker="o",
                markersize=5,
                label=label,
                zorder=3,
            )

        # Reference lines
        ax.axvline(0, color=COLORS["highlight"], linewidth=1.5, linestyle="--", alpha=0.7)
        ax.text(
            0.3, ax.get_ylim()[1] * 0.97,
            "Timeout\ncalled",
            color=COLORS["highlight"],
            fontsize=9,
            va="top",
        )
        ax.axhline(0.5, color=COLORS["neutral"], linewidth=0.8, linestyle=":", alpha=0.4)
        ax.text(
            _WINDOW_AFTER - 0.5, 0.505,
            "50/50 (no momentum)",
            color=COLORS["neutral"],
            fontsize=8,
            va="bottom",
            ha="right",
        )

        ax.set_xlabel(
            "Baskets Before / After Timeout"
            "  (only made shots counted)"
        )
        ax.set_ylabel(
            "% of Baskets by the Team on a Run"
        )
        ax.set_xlim(-_WINDOW_BEFORE - 0.5, _WINDOW_AFTER + 0.5)
        ax.set_xticks(range(-_WINDOW_BEFORE, _WINDOW_AFTER + 1))
        ax.set_xticklabels(
            [f"{i}" if i != 0 else "TO" for i in range(-_WINDOW_BEFORE, _WINDOW_AFTER + 1)]
        )
        ax.legend(loc="upper right")

        fig.text(
            0.13,
            0.02,
            (
                f"{self._n_timeout_events + self._n_control_events:,}"
                " late-game scoring runs · NCAA Tournament"
            ),
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
        return fig
