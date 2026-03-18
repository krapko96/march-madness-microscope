"""
The hook: The NBA's three-point revolution is well-documented. But has it infected March Madness too? College basketball is supposed to be different — more gritty, more post play, more mid-range. Is that actually true anymore?
Using shot x/y across all games from 2010 to 2025, you build animated shot heatmaps, one per year. Classify every shot into zones: at the rim (distance < 5), mid-range (5–19), and three-point (19+). The prediction: you'll see the mid-range slowly bleed out year over year, replaced by a barbell of rim attacks and threes — the same pattern the NBA saw, just lagging by a few years.
The viral visual: An animated heatmap of the half-court, year by year, where mid-range shots literally vanish like a species going extinct. Alternatively, a simple area chart showing the share of shots from each zone, 2010–2025. Title it "The Mid-Range is Dead. March Madness Killed It." The analytics crowd AND the "they don't play real basketball anymore" crowd will both share this for opposite reasons.
Implementation: For every game file, extract shot_x, shot_y, compute distance from basket (roughly sqrt((shot_x - 25)^2 + shot_y^2)), bin into rim/mid/three zones, aggregate by tournament year from the schedule file. Heatmaps via kernel density estimation on x,y coordinates per year.

For every game file, extract shot_x, shot_y, compute distance from basket (roughly sqrt((shot_x - 25)^2 + shot_y^2)),
bin into rim/mid/three zones, aggregate by tournament year from the schedule file.
Heatmaps via kernel density estimation on x,y coordinates per year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from analysis.base import Analysis
from analysis.data_loader import TournamentData
from analysis.plotting import (
    COLORS,
    add_source_note,
    create_figure,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Basket is at the center of the baseline: x=25, y=0
_BASKET_X = 25.0
_BASKET_Y = 0.0

# Zone distance thresholds (ESPN coordinate units)
_RIM_MAX = 5.0
_MID_MAX = 19.0

_ZONES = ["Rim", "Mid-Range", "Three"]
_ZONE_COLORS = [
    COLORS["favorite"],   # blue  — rim
    COLORS["highlight"],  # amber — mid-range
    COLORS["underdog"],   # red   — three
]


class MidRangeExtinctionEvent(Analysis):
    slug = "mid_range_extinction_event"
    title = "The Mid-Range Extinction Event"
    description = "How the mid-range shot vanished from March Madness, 2014–2025."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        plays = data.plays.copy()

        # Keep only tracked field-goal attempts (exclude free throws and unlocated shots)
        shots = plays[
            plays["shot_x"].notna()
            & plays["free_throw"].fillna(False).eq(False)
        ].copy()

        # Ensure coordinate columns are plain floats (CSV may load as object)
        shots["shot_x"] = pd.to_numeric(shots["shot_x"], errors="coerce")
        shots["shot_y"] = pd.to_numeric(shots["shot_y"], errors="coerce")
        shots = shots.dropna(subset=["shot_x", "shot_y"])

        # Compute Euclidean distance from basket
        sx = shots["shot_x"].to_numpy(dtype=float)
        sy = shots["shot_y"].to_numpy(dtype=float)
        shots["distance"] = np.sqrt((sx - _BASKET_X) ** 2 + (sy - _BASKET_Y) ** 2)

        # Classify into zones
        shots["zone"] = pd.cut(
            shots["distance"],
            bins=[-np.inf, _RIM_MAX, _MID_MAX, np.inf],
            labels=_ZONES,
        )

        # Aggregate: shot counts per year × zone
        grouped = (
            shots.groupby(["year", "zone"], observed=True)
            .size()
            .reset_index(name="count")
        )

        # Compute percentage share within each year
        year_totals = grouped.groupby("year")["count"].transform("sum")
        grouped["share"] = grouped["count"] / year_totals * 100

        # Store metadata for plot footer
        self._total_shots = int(shots.shape[0])
        years = sorted(grouped["year"].unique())
        self._year_range = f"{years[0]}–{years[-1]}" if years else "N/A"

        return grouped

    def plot(self, results: pd.DataFrame) -> Figure:
        fig, ax = create_figure(
            title="The Mid-Range Extinction Event",
            subtitle="Share of field-goal attempts by shot zone — NCAA Tournament 2014–2025",
            figsize=(14, 8),
        )

        # Pivot to wide format: index=year, columns=zone, values=share
        wide = (
            results.pivot_table(index="year", columns="zone", values="share", observed=True)
            .reindex(columns=_ZONES, fill_value=0)
        )

        years = wide.index.to_numpy()
        zone_arrays = [wide[zone].to_numpy() for zone in _ZONES]

        ax.stackplot(years, zone_arrays, colors=_ZONE_COLORS, alpha=0.85)

        # --- Zone labels positioned at midpoint of each band (final year) ---
        cumulative = np.zeros(len(years))
        for zone, arr, color in zip(_ZONES, zone_arrays, _ZONE_COLORS):
            band_mid = cumulative + arr / 2
            # Label at center of the time axis
            mid_idx = len(years) // 2
            ax.text(
                years[mid_idx],
                band_mid[mid_idx],
                zone,
                color="white",
                fontsize=11,
                fontweight="bold",
                ha="center",
                va="center",
                alpha=0.9,
            )
            cumulative += arr

        # --- Axes ---
        ax.set_xlim(years[0], years[-1])
        ax.set_ylim(0, 100)
        ax.set_xlabel("Tournament Year")
        ax.set_ylabel("Share of Shot Attempts (%)")
        ax.set_xticks(years)

        # --- Legend ---
        legend_handles = [
            Patch(facecolor=color, label=zone, alpha=0.85)
            for zone, color in zip(_ZONES, _ZONE_COLORS)
        ]
        ax.legend(handles=legend_handles, loc="upper right", fontsize=9)

        # --- Footer ---
        fig.text(
            0.13, 0.02,
            f"n = {self._total_shots:,} field-goal attempts ({self._year_range})"
            "  ·  Shot coordinates not available before 2014",
            fontsize=8,
            color=COLORS["neutral"],
        )
        add_source_note(fig)
        fig.tight_layout(rect=[0, 0.04, 1, 0.95])
        return fig
