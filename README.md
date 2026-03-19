# March Madness Microscope

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Play-by-play data from every NCAA Tournament game (2009–2025), scraped from ESPN and dissected through statistical analyses with publication-quality visualizations.

**867 games. 250,000+ plays. 10 questions answered so far.**

---

## The Analyses

| Analysis                           | Question                                                             |
| ---------------------------------- | -------------------------------------------------------------------- |
| **The Choke Clock**                | When exactly do favorites lose their grip in upset games?            |
| **First to 20 Wins?**              | How predictive is reaching each scoring milestone first?             |
| **The Timeout Effect**             | Does calling timeout actually stop a scoring run?                    |
| **One-Man Wrecking Crew**          | Does leaning on a single scorer help or hurt?                        |
| **The Point of No Return**         | When is a game truly over? A phase diagram of garbage time.          |
| **Crowd Wants Upsets**             | Do bigger crowds produce more upsets?                                |
| **Cinderella Second Chances**      | Do underdogs get better second-half upset chances over time?         |
| **The Mid-Range Extinction Event** | How has shot selection shifted away from mid-range in March Madness? |
| **The Court Has a Cold Spot**      | Which floor zones become shooting dead zones as rounds advance?      |
| **Where Does the Time Go?**        | How much real-clock time does a game actually consume?               |

More analyses coming.

---

## Getting Started

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install dependencies
git clone https://github.com/kenrapko96/march-madness-microscope.git
cd march-madness-microscope
uv sync
```

---

## Data

The pre-scraped dataset (2009–2025, ~118 MB of CSVs) is hosted on Hugging Face:

**[kenrapko96/march-madness-2026](https://huggingface.co/datasets/kenrapko96/march-madness-2026)**

Download it with the Hugging Face CLI (included with `uv sync`):

```bash
huggingface-cli download kenrapko96/march-madness-2026 \
  --repo-type dataset \
  --local-dir data/march_madness
```

The analyses expect data at `data/march_madness/{year}/schedule.csv` and `data/march_madness/{year}/{game_id}.csv`.

### Scrape It Yourself

To pull fresh play-by-play from ESPN's public API:

```bash
uv run python scraping/scrape_espn_pbp.py           # all years (2009–2025)
uv run python scraping/scrape_espn_pbp.py --year 2025  # single year
```

The scraper resumes automatically — already-downloaded games are skipped.

---

## Running Analyses

```bash
# List all available analyses
uv run python -m analysis --list

# Run everything and write PNGs to output/
uv run python -m analysis --run all

# Run one analysis
uv run python -m analysis --run choke_clock

# Filter by year range
uv run python -m analysis --run all --years 2015-2025

# Multiple analyses, specific years
uv run python -m analysis --run choke_clock the_three_point_trap --years 2018,2019,2022
```

Output lands in `output/`.

---

## Charts

### The Choke Clock
![The Choke Clock](output/choke_clock.png)

### First to 20 Wins?
![First to 20 Wins?](output/first_to_20_wins.png)

### The Timeout Effect
![The Timeout Effect](output/the_timeout_effect.png)

### One-Man Wrecking Crew
![One-Man Wrecking Crew](output/one_man_wrecking_crew.png)

### The Point of No Return (Garbage Time)
![The Point of No Return](output/garbage_time.png)

### Crowd Wants Upsets
![Crowd Wants Upsets](output/crowd_wants_upsets.png)

### Cinderella Second Chances
![Cinderella Second Chances](output/cinderella_second_chances.png)

### The Mid-Range Extinction Event
![The Mid-Range Extinction Event](output/mid_range_extinction_event.png)

### The Court Has a Cold Spot
![The Court Has a Cold Spot](output/the_court_has_a_cold_spot.png)

### Where Does the Time Go?
![Where Does the Time Go?](output/where_does_the_time_go.png)

---

## Project Structure

```
scraping/               # ESPN play-by-play scraper
analysis/
  analyses/             # one module per analysis — add yours here
  base.py               # Analysis abstract base class + registry
  data_loader.py        # TournamentData container (schedule + plays)
  plotting.py           # shared dark-mode matplotlib theme
data/march_madness/     # raw CSVs by year (not in repo — see Data section)
output/                 # generated visualizations
```

### Adding Your Own Analysis

The framework uses a plugin pattern — every subclass of `Analysis` auto-registers itself:

```python
# analysis/analyses/my_analysis.py
from analysis.base import Analysis
from analysis.data_loader import TournamentData
import pandas as pd
from matplotlib.figure import Figure

class MyAnalysis(Analysis):
    slug = "my_analysis"
    title = "My Analysis Title"
    description = "One-sentence description shown in --list."

    def analyze(self, data: TournamentData) -> pd.DataFrame:
        # data.plays  — 250k+ play-by-play rows
        # data.schedule — game metadata (seeds, attendance, venue, …)
        return pd.DataFrame(...)

    def plot(self, results: pd.DataFrame) -> Figure:
        # Return a matplotlib Figure
        ...
```

Then add one import line to `analysis/analyses/__init__.py` and run:

```bash
uv run python -m analysis --run my_analysis
```

---

## Data Schema

Each play has 45+ columns including shot coordinates, score state, possession, timeouts, win probability, wallclock timestamps, referee names, and venue metadata. See `analysis/data_loader.py` for the full column list.

Data covers 2009–2025 (no 2020 — covid).

---

## Acknowledgments

The ESPN scraper was inspired by [ncaahoopR](https://github.com/lbenz730/ncaahoopR) by Luke Benz, an R package for accessing NCAA basketball play-by-play data.

