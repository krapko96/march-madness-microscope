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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import COLORS, add_source_note

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# ESPN coordinate system (confirmed from data):
#   x ∈ [0, 50]  — court width in feet, center at x=25
#   y             — distance from basket center in feet; basket/rim at y≈0,
#                   y increases toward half court
#
# Real-court geometry in this coordinate system:
#   Basket center:   (25, 0)         — matches ESPN shot data
#   Backboard:       y ≈ -1.25       — 15" behind basket center
#   Baseline:        y ≈ -5.25       — 4 ft from backboard to baseline + 1.25 ft rim offset
#   Free-throw line: y ≈ 13.75       — 15 ft from backboard face = 15 - 1.25 from basket
#   Paint top:       y = 13.75       — (= FT line, 19 ft from baseline: -5.25 + 19 = 13.75)
#   3-pt arc:        r = 22.15 ft from basket center (NCAA distance: 22 ft 1¾ in)
_BASKET_X = 25.0
_BASKET_Y = 0.0
_BASELINE_Y = -5.25       # 4 ft (backboard setback) + 1.25 ft (rim offset) behind basket
_BACKBOARD_Y = -1.25      # 15 inches behind basket center
_FT_LINE_Y = 13.75        # 15 ft from backboard face − 1.25 ft rim offset
_PAINT_LEFT_X = 19.0      # 25 − 6 (NCAA lane is 12 ft wide)
_PAINT_WIDTH = 12.0       # NCAA lane width
_PAINT_HEIGHT = 19.0      # 19 ft from baseline to FT line (standard NCAA)

_BIN_SIZE = 5          # grid cell side length in ESPN coordinate units
_MIN_ATTEMPTS = 12     # minimum FGA per zone to render (avoids noise)

# Round grouping
_FIRST_WEEKEND_ROUNDS = {"First Four", "Round of 64", "Round of 32"}
_FINAL_FOUR_ROUNDS = {"Final Four", "Championship"}

_GROUP_FIRST_WEEKEND = "Round of 64 & 32"
_GROUP_FINAL_FOUR = "Final Four+"

# Court line color (muted on dark bg)
_COURT_COLOR = "#94a3b8"
_COURT_ALPHA = 0.55

# Crop the court view to the shooting zone.
# Show from slightly below the baseline (_BASELINE_Y − 1 ≈ −6.25) up to
# y=32 — enough padding above the three-point arc (peaks at y≈22).
_COURT_CROP_Y_MAX = 32
_COURT_CROP_Y_MIN = _BASELINE_Y - 1.0  # ≈ -6.25, gives ~1 ft padding below baseline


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
    """Draw a half-court outline on *ax* using ESPN coordinate conventions.

    ESPN shot coordinates (confirmed from data):
      x ∈ [0, 50]  — court width in feet, x=25 at center.
      y             — feet from basket center; y=0 at rim, y increases
                      toward half court.

    All court features are positioned relative to the **basket at (25, 0)**
    using real NCAA measurements:
      Baseline:        y = −5.25  (behind the basket)
      Paint (lane):    x = 19–31, y = −5.25 … 13.75  (12 ft wide × 19 ft deep)
      Free-throw line: y = 13.75  (15 ft from backboard − 1.25 ft rim offset)
      Three-point arc: r = 22.15 ft from basket center  (NCAA 22 ft 1¾ in)
      Restricted area: r = 4 ft from basket center
    """
    lw = 1.6
    kw = dict(color=_COURT_COLOR, linewidth=lw, alpha=_COURT_ALPHA, zorder=3)

    # ---- Outer boundary ----
    ax.plot([0, 50], [_BASELINE_Y, _BASELINE_Y], **kw)               # baseline
    ax.plot([0, 0],  [_BASELINE_Y, _COURT_CROP_Y_MAX], **kw)         # left sideline
    ax.plot([50, 50], [_BASELINE_Y, _COURT_CROP_Y_MAX], **kw)        # right sideline

    # ---- Paint / lane ----
    # NCAA lane: 12 ft wide (x = 19–31), 19 ft from baseline to FT line.
    paint = Rectangle(
        (_PAINT_LEFT_X, _BASELINE_Y), _PAINT_WIDTH, _PAINT_HEIGHT,
        linewidth=lw, edgecolor=_COURT_COLOR, facecolor="none",
        alpha=_COURT_ALPHA, zorder=3,
    )
    ax.add_patch(paint)

    # ---- Backboard (short line behind the basket) ----
    ax.plot([22, 28], [_BACKBOARD_Y, _BACKBOARD_Y],
            linewidth=lw * 1.2, color=_COURT_COLOR,
            alpha=_COURT_ALPHA * 0.8, zorder=4)

    # ---- Restricted area arc (4 ft radius from basket center) ----
    restricted = Arc(
        (_BASKET_X, _BASKET_Y), width=8, height=8,
        angle=0, theta1=0, theta2=180,
        linewidth=lw * 0.8, color=_COURT_COLOR,
        alpha=_COURT_ALPHA * 0.7, zorder=3,
    )
    ax.add_patch(restricted)

    # ---- Free-throw circle: r = 6 ft, center at FT line ----
    ft_solid = Arc(
        (_BASKET_X, _FT_LINE_Y), width=12, height=12,
        angle=0, theta1=0, theta2=180,          # solid upper half (above FT line)
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA, zorder=3,
    )
    ax.add_patch(ft_solid)
    ft_dash = Arc(
        (_BASKET_X, _FT_LINE_Y), width=12, height=12,
        angle=0, theta1=180, theta2=360,         # dashed lower half (inside paint)
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA * 0.45,
        linestyle="--", zorder=3,
    )
    ax.add_patch(ft_dash)

    # ---- Three-point arc (NCAA radius ≈ 22.15 ft from basket center) ----
    # Corner-three straight lines run parallel to the sideline from the
    # baseline up to where they meet the arc.
    arc_radius = 22.15
    corner_x_l = _BASKET_X - arc_radius   # ≈ 2.85
    corner_x_r = _BASKET_X + arc_radius   # ≈ 47.15

    # y where the arc intersects the corner-three straight line:
    #   y_join = sqrt(r² − (corner_x − basket_x)²) — but corner_x IS at
    #   distance r from basket_x, so y_join ≈ 0.  We compute it precisely.
    dx = abs(corner_x_r - _BASKET_X)
    y_join_sq = arc_radius ** 2 - dx ** 2
    y_join = float(np.sqrt(max(y_join_sq, 0.0)))  # ≈ 0.0

    # Straight portions from baseline up to the arc join point
    ax.plot([corner_x_l, corner_x_l], [_BASELINE_Y, y_join], **kw)
    ax.plot([corner_x_r, corner_x_r], [_BASELINE_Y, y_join], **kw)

    # Arc from right corner join to left corner join
    theta_r = float(np.degrees(np.arctan2(y_join, corner_x_r - _BASKET_X)))
    theta_l = float(np.degrees(np.arctan2(y_join, corner_x_l - _BASKET_X)))
    three_arc = Arc(
        (_BASKET_X, _BASKET_Y), width=arc_radius * 2, height=arc_radius * 2,
        angle=0, theta1=theta_r, theta2=theta_l,
        linewidth=lw, color=_COURT_COLOR, alpha=_COURT_ALPHA, zorder=3,
    )
    ax.add_patch(three_arc)

    # ---- Rim (small filled circle at basket) ----
    rim = Circle(
        (_BASKET_X, _BASKET_Y), radius=0.9,
        linewidth=lw, edgecolor=_COURT_COLOR, facecolor="#334155",
        alpha=min(1.0, _COURT_ALPHA + 0.25), zorder=5,
    )
    ax.add_patch(rim)

    # ---- Axes / aspect ----
    ax.set_xlim(0, 50)
    ax.set_ylim(_COURT_CROP_Y_MIN, _COURT_CROP_Y_MAX)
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
        "Round of 64 & 32 vs Final Four+ shot efficiency heatmaps."
    )

    # Populated in analyze(), consumed in plot()
    _overall_fg_pct: float = 0.45
    _total_shots: int = 0
    _year_range: str = ""
    _group_counts: dict = {}

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays  # read-only reference; no mutation below

        # Filter to tracked field-goal attempts with valid coordinates
        shots = plays[
            plays["shot_x"].notna()
            & plays["free_throw"].fillna(False).eq(False)
        ].copy()  # first copy: we mutate shot_x/shot_y below

        shots["shot_x"] = pd.to_numeric(shots["shot_x"], errors="coerce")
        shots["shot_y"] = pd.to_numeric(shots["shot_y"], errors="coerce")
        shots = shots.dropna(subset=["shot_x", "shot_y", "shot_outcome"])

        # Coordinates not reliable before 2014
        shots = shots[shots["year"] >= 2014]

        # Drop sentinel/garbage values (ESPN encodes missing as INT_MIN ≈ -2.1e9).
        # Threshold: any coordinate outside the physical court bounds is noise.
        shots = shots[
            (shots["shot_x"] >= -1) & (shots["shot_x"] <= 51)
            & (shots["shot_y"] >= -10) & (shots["shot_y"] <= 60)
        ]

        # Clamp to physical court bounds.  A handful of corner threes have
        # shot_y slightly < 0 (behind the baseline); clamping to 0 puts them
        # in the at-rim bin row, which keeps the grid aligned to the court.
        shots["shot_x"] = shots["shot_x"].clip(lower=0.0, upper=50.0)
        shots["shot_y"] = shots["shot_y"].clip(lower=0.0, upper=47.0)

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

        for group in [_GROUP_FIRST_WEEKEND, _GROUP_FINAL_FOUR]:
            subset = shots[shots["round_group"] == group]
            if len(subset) == 0:
                continue
            zones = _compute_zone_fg(subset, min_attempts=_MIN_ATTEMPTS)
            zones["round_group"] = group
            frames.append(zones)

        return pd.concat(frames, ignore_index=True)

    def plot(self, results: pd.DataFrame) -> Figure:
        groups = [_GROUP_FIRST_WEEKEND, _GROUP_FINAL_FOUR]
        panel_titles = [_GROUP_FIRST_WEEKEND, _GROUP_FINAL_FOUR]

        # Colormap range from the two main groups
        main = results[results["round_group"].isin(groups)]
        if main.empty:
            vmin, vmax = 0.30, 0.65
        else:
            vmin = float(np.clip(main["fg_pct"].quantile(0.05), 0.20, 0.45))
            vmax = float(np.clip(main["fg_pct"].quantile(0.95), 0.55, 0.80))

        vcenter = float(np.clip(self._overall_fg_pct, vmin + 0.001, vmax - 0.001))
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
        # Cyan → slate → red: cyan pops against the dark background;
        # RdBu_r's blue end blends into the #1e293b axes background.
        cmap = LinearSegmentedColormap.from_list(
            "court_efficiency",
            ["#06b6d4", "#64748b", "#ef4444"],
            N=256,
        )

        # --- Figure ---
        fig = plt.figure(figsize=(18, 8))
        fig.patch.set_facecolor("#0f172a")

        # Court is 50 wide × (_COURT_CROP_Y_MAX − _COURT_CROP_Y_MIN) tall in
        # data coords.  We use equal aspect, so panel height in figure space ≈
        # panel_width × (crop_range / 50).  Panels placed with a gap for symmetry.
        ax_l = fig.add_axes([0.03, 0.13, 0.44, 0.78])
        ax_r = fig.add_axes([0.51, 0.13, 0.44, 0.78])

        for ax, group, title in zip([ax_l, ax_r], groups, panel_titles):
            ax.set_facecolor("#1e293b")

            # Heatmap rectangles first (below court lines).
            # Extract zone arrays up-front so cmap/norm are applied vectorised
            # over the whole group at once rather than row-by-row via iterrows.
            group_data = results[results["round_group"] == group]
            bxs = group_data["bin_x"].to_numpy(dtype=int) * _BIN_SIZE
            bys = group_data["bin_y"].to_numpy(dtype=int) * _BIN_SIZE
            fgs = group_data["fg_pct"].to_numpy(dtype=float)
            atts = group_data["attempts"].to_numpy(dtype=int)
            colors = cmap(norm(fgs))                           # (N, 4) RGBA array
            alphas = np.clip(atts / 150, 0.45, 0.92)
            half = _BIN_SIZE / 2

            for bx, by, fg, color, alpha in zip(bxs, bys, fgs, colors, alphas):
                # Skip bins whose label center falls outside the visible crop
                label_y = by + half
                if label_y > _COURT_CROP_Y_MAX or label_y < _COURT_CROP_Y_MIN:
                    continue

                ax.add_patch(Rectangle(
                    (bx, by), _BIN_SIZE, _BIN_SIZE,
                    facecolor=color, edgecolor="none",
                    alpha=float(alpha), zorder=2,
                ))
                ax.text(
                    bx + half, label_y,
                    f"{fg:.0%}",
                    ha="center", va="center",
                    fontsize=10, color="white", alpha=0.9,
                    fontweight="bold", zorder=6,
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="black",
                        alpha=0.35,
                        edgecolor="none",
                    ),
                )

            # Court lines on top
            _draw_half_court(ax)

            n_shots = self._group_counts.get(group, 0)
            ax.set_title(
                f"{title}\n{n_shots:,} field-goal attempts",
                fontsize=17, fontweight="bold", color="#f1f5f9", pad=8,
            )

        # --- Shared colorbar ---
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar_ax = fig.add_axes([0.20, 0.08, 0.60, 0.022])
        cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
        cb.set_label(
            f"Field-Goal %  (overall tournament avg: {self._overall_fg_pct:.1%}  =  center of scale)",
            color="#94a3b8", fontsize=13,
        )
        cb.ax.xaxis.set_tick_params(color="#94a3b8")
        plt.setp(cb.ax.xaxis.get_ticklabels(), color="#94a3b8", fontsize=12)
        cb.outline.set_edgecolor("#334155")

        tick_vals = np.linspace(vmin, vmax, 6)
        cb.set_ticks(tick_vals)
        cb.set_ticklabels([f"{v:.0%}" for v in tick_vals])

        # --- Footer ---
        fig.text(
            0.01, 0.01,
            f"n = {self._total_shots:,} field-goal attempts ({self._year_range})  ·  "
            f"Zones with <{_MIN_ATTEMPTS} FGA excluded  ·  "
            "Shot coordinates unavailable before 2014",
            fontsize=11, color=COLORS["neutral"],
        )
        add_source_note(fig)

        return fig
