"""Shared plotting theme, palette, and annotation utilities.

All analyses import from this module so visual consistency is enforced
in one place. To change the global look-and-feel, edit only this file.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

# Primary accent colors
COLORS = {
    "favorite": "#2563EB",   # blue  — higher-seeded / favored team
    "underdog": "#DC2626",   # red   — lower-seeded / upset winner
    "neutral": "#6B7280",    # grey  — annotations, secondary lines
    "highlight": "#F59E0B",  # amber — "point of no return" or key threshold
    "positive": "#059669",   # green — beneficial / above average
    "negative": "#DC2626",   # red   — detrimental / below average
}

# Sequential palette for continuous seed-based encoding (16 seeds)
SEED_PALETTE: list[str] = [
    "#1e3a8a", "#1d4ed8", "#2563eb", "#3b82f6",
    "#60a5fa", "#93c5fd", "#bfdbfe", "#e0f2fe",
    "#fef9c3", "#fef08a", "#fde047", "#facc15",
    "#f59e0b", "#d97706", "#b45309", "#92400e",
]


def seed_color(seed: int) -> str:
    """Return a hex color for a given seed (1–16)."""
    idx = max(0, min(15, seed - 1))
    return SEED_PALETTE[idx]


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

def apply_theme() -> None:
    """Apply the project-wide matplotlib theme to rcParams.

    Call once at the top of any script or in the CLI runner before
    creating figures.
    """
    mpl.rcParams.update(
        {
            # Figure
            "figure.facecolor": "#0f172a",
            "figure.dpi": 150,
            "savefig.facecolor": "#0f172a",
            "savefig.bbox": "tight",
            # Axes
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#cbd5e1",
            "axes.titlecolor": "#f1f5f9",
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#334155",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            # Ticks
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            # Lines
            "lines.linewidth": 2.0,
            # Legend
            "legend.facecolor": "#1e293b",
            "legend.edgecolor": "#334155",
            "legend.labelcolor": "#cbd5e1",
            "legend.fontsize": 9,
            # Text
            "text.color": "#cbd5e1",
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "sans-serif"],
        }
    )


# ---------------------------------------------------------------------------
# Figure factory
# ---------------------------------------------------------------------------

def create_figure(
    title: str,
    subtitle: str = "",
    figsize: tuple[float, float] = (12, 7),
) -> tuple[Figure, Axes]:
    """Create a themed figure with an optional two-line title block.

    Returns:
        (fig, ax) — the Figure and its primary Axes.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if subtitle:
        fig.suptitle(title, fontsize=16, fontweight="bold", color="#f1f5f9", y=0.97)
        ax.set_title(subtitle, fontsize=10, color="#94a3b8", pad=10)
    else:
        ax.set_title(title, fontsize=15, fontweight="bold")

    return fig, ax


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def annotate_point(
    ax: Axes,
    x: float,
    y: float,
    label: str,
    *,
    color: str = COLORS["highlight"],
    offset: tuple[float, float] = (12, 12),
    fontsize: int = 9,
) -> None:
    """Annotate a specific data point with an arrow and label."""
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(x + offset[0], y + offset[1]),
        fontsize=fontsize,
        color=color,
        arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
    )


def add_threshold_line(
    ax: Axes,
    value: float,
    label: str,
    *,
    axis: str = "y",
    color: str = COLORS["highlight"],
    linestyle: str = "--",
    fontsize: int = 9,
) -> None:
    """Draw a labeled horizontal or vertical reference line."""
    if axis == "y":
        ax.axhline(value, color=color, linestyle=linestyle, linewidth=1.2, alpha=0.8)
        ax.text(
            ax.get_xlim()[0],
            value,
            f" {label}",
            color=color,
            fontsize=fontsize,
            va="bottom",
        )
    else:
        ax.axvline(value, color=color, linestyle=linestyle, linewidth=1.2, alpha=0.8)
        ax.text(
            value,
            ax.get_ylim()[1],
            f" {label}",
            color=color,
            fontsize=fontsize,
            ha="left",
            va="top",
        )


def add_source_note(fig: Figure, note: str = "Data: ESPN via espn.com") -> None:
    """Add a small source attribution at the bottom of the figure."""
    fig.text(
        0.99,
        0.01,
        note,
        ha="right",
        va="bottom",
        fontsize=7,
        color="#475569",
        style="italic",
    )
