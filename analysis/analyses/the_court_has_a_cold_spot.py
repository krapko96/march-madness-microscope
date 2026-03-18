"""
The hook: Forget hot shooting. There are specific locations on the court where March Madness
shooters collectively go to die — and they're not where you'd expect.

Using shot x,y with make/miss, we build a shot efficiency map of the tournament — not just
where teams shoot from, but where they make shots. Certain zones on the court (particularly
the mid-range wings) have dramatically different efficiency depending on whether it's the
first weekend or the Final Four. The deeper the tournament goes, the more the "cold spots"
expand. By the Final Four, the only efficient shot on the court is at the rim or a wide-open
corner three. Everything else is a graveyard.

Implementation: Bin the court into 5x5 grid zones using shot_x, shot_y. Compute FG% per zone.
Segment by tournament round group. Compare zone efficiency across rounds via side-by-side
half-court heatmaps (red = above-average efficiency, blue = below-average).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_BASKET_X = 25.0
_BASKET_Y = 0.0

_BIN_SIZE = 5          # grid cell side length in ESPN coordinate units
_MIN_ATTEMPTS = 20     # minimum FGA per zone to render (avoids noise)
_MIN_ATTEMPTS_FF = 12  # lower threshold for Final Four+ (smaller sample)

# Round grouping
_FIRST_WEEKEND_ROUNDS = {"First Four", "Round of 64", "Round of 32"}
_FINAL_FOUR_ROUNDS = {"Final Four", "Championship"}

_GROUP_FIRST_WEEKEND = "First Weekend"
_GROUP_FINAL_FOUR = "Final Four+"
_GROUP_ALL = "All Rounds"

# Court line color (muted on dark bg)
_COURT_COLOR = "#94a3b8"
_COURT_ALPHA = 0.55


# ---------------------------------------------------------------------------
# Round inference (duplicated from where_does_the_time_go.py per project convention)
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
# Court drawing
# ---------------------------------------------------------------------------

def _draw_half_court(ax: plt.Axes) -> None:
    """Draw a half-court outline on ax using ESPN coordinate conventions.

    ESPN coords: x in [0, 50], y in [0, 47]. Basket at (25, 0). Baseline at y=0.
    """
    lw = 1.4
    kw = dict(color=_COURT_COLOR, linewidth=lw, alpha=_COURT_ALPHA, zorder=3)

    # Outer boundary
    ax.plot([0, 50], [0, 0], **kw)       # baseline
    ax.plot([0, 0], [0, 47], **kw)       # left sideline
    ax.plot([50, 50], [0, 47], **kw)     # right sideline
    ax.plot([0, 50], [47, 47], **kw)     # half-court line

    # Paint / lane (16 ft wide, 19 ft deep in NCAA)
    paint = Rectangle(
        (17, 0), 16, 19,
        linewidth=lw, edgecolor=_COURT_COLOR, facecolor="none", alpha=_COURT_ALPHA, zorder=3
    )
    ax.add_patch(paint)

    # Free-throw circle (solid upper half, dashed lower half)
    ft_circle = Arc(
        (25, 19), width=12, height=12,
        angle=0, theta1=0, theta2=180,
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA, zorder=3
    )
    ax.add_patch(ft_circle)
    ft_circle_dash = Arc(
        (25, 19), width=12, height=12,
        angle=0, theta1=180, theta2=360,
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA * 0.5,
        linestyle="--", zorder=3
    )
    ax.add_patch(ft_circle_dash)

    # Three-point arc (NCAA: ~22.15 ESPN units from basket)
    # Corner-three lines run from baseline to where arc begins (~y=3.15)
    corner_x_left = 25 - 22.15
    corner_x_right = 25 + 22.15
    corner_y = 3.15

    ax.plot([corner_x_left, corner_x_left], [0, corner_y], **kw)
    ax.plot([corner_x_right, corner_x_right], [0, corner_y], **kw)

    arc_angle1 = float(np.degrees(np.arctan2(corner_y, corner_x_left - 25)))
    arc_angle2 = float(np.degrees(np.arctan2(corner_y, corner_x_right - 25)))
    three_arc = Arc(
        (25, 0), width=44.3, height=44.3,
        angle=0, theta1=arc_angle2, theta2=arc_angle1,
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA, zorder=3
    )
    ax.add_patch(three_arc)

    # Rim
    rim = Circle(
        (25, 0), radius=0.75,
        linewidth=lw, edgecolor=_COURT_COLOR, facecolor="none",
        alpha=min(1.0, _COURT_ALPHA + 0.2), zorder=4
    )
    ax.add_patch(rim)

    # Backboard
    ax.plot([23.0, 27.0], [-0.5, -0.5], **kw)

    ax.set_xlim(0, 50)
    ax.set_ylim(-1, 47)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# Zone efficiency computation
# ---------------------------------------------------------------------------

def _compute_zone_fg(shots: pd.DataFrame, min_attempts: int) -> pd.DataFrame:
    """Aggregate shots into 5x5 grid zones and compute FG% per zone."""
    df = shots.copy()
    df["bin_x"] = (df["shot_x"] // _BIN_SIZE).astype(int)
    df["bin_y"] = (df["shot_y"] // _BIN_SIZE).astype(int)
    df["made"] = (df["shot_outcome"] == "made").astype(int)

    grouped = (
        df.groupby(["bin_x", "bin_y"])
        .agg(attempts=("made", "count"), makes=("made", "sum"))
        .reset_index()
    )
    grouped = grouped[grouped["attempts"] >= min_attempts].copy()
    grouped["fg_pct"] = grouped["makes"] / grouped["attempts"]
    return grouped


# ---------------------------------------------------------------------------
# Analysis class
# ---------------------------------------------------------------------------

class TheCourtHasAColdSpot(Analysis):
    slug = "the_court_has_a_cold_spot"
    title = "The Court Has a Cold Spot"
    description = (
        "How defensive intensity creates expanding cold zones as the tournament deepens — "
        "First Weekend vs Final Four+ shot efficiency heatmaps."
    )

    # Populated in analyze(), consumed in plot()
    _overall_fg_pct: float = 0.45
    _total_shots: int = 0
    _year_range: str = ""
    _group_counts: dict

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()

        # Filter to tracked field-goal attempts with valid coordinates
        shots = plays[
            plays["shot_x"].notna()
            & plays["free_throw"].fillna(False).eq(False)
        ].copy()

        shots["shot_x"] = pd.to_numeric(shots["shot_x"], errors="coerce")
        shots["shot_y"] = pd.to_numeric(shots["shot_y"], errors="coerce")
        shots = shots.dropna(subset=["shot_x", "shot_y", "shot_outcome"])

        # Coordinates not reliable before 2014
        shots = shots[shots["year"] >= 2014].copy()

        # Infer round names from schedule, join onto shots via game_id
        sched_with_rounds = _infer_rounds(data.schedule)
        round_map = (
            sched_with_rounds[["game_id", "round_name"]]
            .drop_duplicates("game_id")
            .set_index("game_id")["round_name"]
        )
        shots["round_name"] = shots["game_id"].map(round_map)
        shots = shots[shots["round_name"].notna() & (shots["round_name"] != "Unknown")]

        # Assign round groups (None for rounds not in either group, e.g. Sweet 16 / Elite Eight)
        def _group(rn: str) -> str | None:
            if rn in _FIRST_WEEKEND_ROUNDS:
                return _GROUP_FIRST_WEEKEND
            if rn in _FINAL_FOUR_ROUNDS:
                return _GROUP_FINAL_FOUR
            return None

        shots["round_group"] = shots["round_name"].map(_group)

        # Metadata for plot annotations
        self._total_shots = len(shots)
        years = sorted(shots["year"].dropna().unique())
        self._year_range = f"{int(years[0])}–{int(years[-1])}" if years else "N/A"
        made_all = (shots["shot_outcome"] == "made").sum()
        self._overall_fg_pct = float(made_all / len(shots)) if len(shots) > 0 else 0.45
        self._group_counts = {
            _GROUP_FIRST_WEEKEND: int((shots["round_group"] == _GROUP_FIRST_WEEKEND).sum()),
            _GROUP_FINAL_FOUR: int((shots["round_group"] == _GROUP_FINAL_FOUR).sum()),
        }

        # Compute zone efficiency per group
        frames: list[pd.DataFrame] = []

        # All-rounds baseline (used for overall FG% already; include for reference)
        all_zones = _compute_zone_fg(shots, min_attempts=1)
        all_zones["round_group"] = _GROUP_ALL
        frames.append(all_zones)

        for group, min_att in [
            (_GROUP_FIRST_WEEKEND, _MIN_ATTEMPTS),
            (_GROUP_FINAL_FOUR, _MIN_ATTEMPTS_FF),
        ]:
            subset = shots[shots["round_group"] == group]
            if len(subset) == 0:
                continue
            zones = _compute_zone_fg(subset, min_attempts=min_att)
            zones["round_group"] = group
            frames.append(zones)

        return pd.concat(frames, ignore_index=True)

    def plot(self, results: pd.DataFrame) -> Figure:
        groups = [_GROUP_FIRST_WEEKEND, _GROUP_FINAL_FOUR]
        panel_titles = ["First Weekend", "Final Four+"]

        # Colormap range from the two main groups
        main = results[results["round_group"].isin(groups)]
        if main.empty:
            vmin, vmax = 0.30, 0.65
        else:
            vmin = float(np.clip(main["fg_pct"].quantile(0.05), 0.20, 0.45))
            vmax = float(np.clip(main["fg_pct"].quantile(0.95), 0.55, 0.80))

        vcenter = float(np.clip(self._overall_fg_pct, vmin + 0.001, vmax - 0.001))
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        cmap = plt.cm.RdBu_r  # type: ignore[attr-defined]

        # --- Figure ---
        fig = plt.figure(figsize=(18, 10))
        fig.patch.set_facecolor("#0f172a")

        fig.text(
            0.5, 0.97,
            "The Court Has a Cold Spot",
            ha="center", va="top",
            fontsize=20, fontweight="bold", color="#f1f5f9",
        )
        fig.text(
            0.5, 0.92,
            f"Field-goal percentage by court zone — NCAA Tournament {self._year_range}  ·  "
            "Red = above average  ·  Blue = below average",
            ha="center", va="top",
            fontsize=11, color="#94a3b8",
        )

        ax_l = fig.add_axes([0.04, 0.11, 0.43, 0.76])
        ax_r = fig.add_axes([0.52, 0.11, 0.43, 0.76])

        for ax, group, title in zip([ax_l, ax_r], groups, panel_titles):
            ax.set_facecolor("#1e293b")

            # Heatmap rectangles first (below court lines)
            group_data = results[results["round_group"] == group]
            for _, row in group_data.iterrows():
                bx = int(row["bin_x"]) * _BIN_SIZE
                by = int(row["bin_y"]) * _BIN_SIZE
                fg = float(row["fg_pct"])
                att = int(row["attempts"])

                color = cmap(norm(fg))
                alpha = float(np.clip(att / 150, 0.45, 0.92))

                ax.add_patch(Rectangle(
                    (bx, by), _BIN_SIZE, _BIN_SIZE,
                    facecolor=color, edgecolor="none",
                    alpha=alpha, zorder=2,
                ))

                # FG% label
                ax.text(
                    bx + _BIN_SIZE / 2, by + _BIN_SIZE / 2,
                    f"{fg:.0%}",
                    ha="center", va="center",
                    fontsize=6.5, color="white", alpha=0.85,
                    fontweight="bold", zorder=5,
                )

            # Court lines on top
            _draw_half_court(ax)

            n_shots = self._group_counts.get(group, 0)
            ax.set_title(
                f"{title}\n{n_shots:,} field-goal attempts",
                fontsize=13, fontweight="bold", color="#f1f5f9", pad=8,
            )

        # --- Shared colorbar ---
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar_ax = fig.add_axes([0.20, 0.045, 0.60, 0.022])
        cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
        cb.set_label(
            f"Field-Goal %  (overall tournament avg: {self._overall_fg_pct:.1%}  =  center of scale)",
            color="#94a3b8", fontsize=9,
        )
        cb.ax.xaxis.set_tick_params(color="#94a3b8")
        plt.setp(cb.ax.xaxis.get_ticklabels(), color="#94a3b8", fontsize=8)
        cb.outline.set_edgecolor("#334155")

        tick_vals = np.linspace(vmin, vmax, 6)
        cb.set_ticks(tick_vals)
        cb.set_ticklabels([f"{v:.0%}" for v in tick_vals])

        # --- Footer ---
        fig.text(
            0.04, 0.01,
            f"n = {self._total_shots:,} field-goal attempts ({self._year_range})  ·  "
            f"Zones with <{_MIN_ATTEMPTS} FGA excluded (Final Four+: <{_MIN_ATTEMPTS_FF})  ·  "
            "Shot coordinates unavailable before 2014",
            fontsize=7.5, color=COLORS["neutral"],
        )
        add_source_note(fig)

        return fig
