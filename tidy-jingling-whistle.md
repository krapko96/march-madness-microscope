# Plan: Implement "The Mid-Range Extinction Event" Analysis

## Context
The file `analysis/analyses/the_mid_range_extinction_event.py` contains only a docstring describing an analysis of how the mid-range shot has disappeared from March Madness over time. The goal is to implement this as a full analysis following the project's established `Analysis` base class pattern — producing a stacked area chart showing rim/mid-range/three-point shot share by year.

**Key data constraint:** Shot coordinate data (`shot_x`, `shot_y`) is only available from **2014–2025** (not 2010 as the docstring mentions). The analysis will cover 2014–2025 (12 seasons, skipping 2020).

## Implementation

### 1. Implement `analyze()` in `MidRangeExtinctionEvent(Analysis)`

- **Filter plays** to rows where `shot_x` is not null and `free_throw` is False (exclude free throws from zone analysis)
- **Compute shot distance** from basket: `sqrt((shot_x - 25)^2 + shot_y^2)` — basket is at (25, 0)
- **Classify into zones:**
  - Rim: distance < 5
  - Mid-range: 5 ≤ distance < 19
  - Three-point: distance ≥ 19
- **Aggregate by year**: count shots per zone per year, compute percentage share
- **Return DataFrame** with columns: `year`, `zone`, `count`, `share`
- Store `self._total_shots` and `self._year_range` for footer

### 2. Implement `plot()` — Stacked Area Chart

- Use `create_figure()` with title "The Mid-Range Extinction Event" and subtitle about shot zone shares
- Pivot the results to wide format (year × zone shares)
- Use `ax.stackplot()` for the stacked area chart with three zones
- Colors: rim = `COLORS["favorite"]` (blue), mid-range = `COLORS["highlight"]` (amber), three = `COLORS["underdog"]` (red)
- Y-axis: 0–100% (shot share), X-axis: years 2014–2025
- Add labels for each zone area
- Add footer with total shot count and year range
- Call `add_source_note(fig)`

### 3. Register the analysis

- Add `the_mid_range_extinction_event` import in `analysis/analyses/__init__.py`
- Add to `__all__` list

## Files to modify
- `analysis/analyses/the_mid_range_extinction_event.py` — full implementation
- `analysis/analyses/__init__.py` — register the new analysis

## Reuse
- `Analysis` base class from `analysis/base.py`
- `TournamentData` from `analysis/data_loader.py`
- `create_figure()`, `COLORS`, `add_source_note()` from `analysis/plotting.py`
- Pattern follows `choke_clock.py` closely (filter plays, compute metrics, aggregate by group, plot)

## Verification
1. `python -m analysis --list` — confirm "mid_range_extinction_event" appears
2. `python -m analysis --run mid_range_extinction_event` — generates `output/mid_range_extinction_event.png`
3. Visually confirm the stacked area chart shows three zones over 2014–2025
