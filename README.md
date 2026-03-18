# March Madness Microscope

Play-by-play data from every NCAA Tournament game (2009-2025), scraped from ESPN and dissected through statistical analyses with publication-quality visualizations.

867 games. 250,000+ plays. 7 questions answered so far.

## The Analyses

| Analysis                   | Question                                                    |
| -------------------------- | ----------------------------------------------------------- |
| **The Choke Clock**        | When exactly do favorites lose their grip in upset games?   |
| **First to 20 Wins?**      | How predictive is reaching each scoring milestone first?    |
| **The Timeout Effect**     | Does calling timeout actually stop a scoring run?           |
| **One-Man Wrecking Crew**  | Does leaning on a single scorer help or hurt?               |
| **The Point of No Return** | When is a game truly over? A phase diagram of garbage time. |
| **Crowd Wants Upsets**     | Do bigger crowds produce more upsets?                       |

More analyses coming.

## Quick Start

```bash
uv sync
python -m analysis --list          # see available analyses
python -m analysis --run all       # run everything
python -m analysis --run choke_clock --years 2015-2025  # filter by year
```

Output lands in `output/`.

## Project Structure

```
scraping/       # ESPN play-by-play scraper
  data/         # raw CSVs by tournament year
analysis/       # analysis framework + individual analyses
  analyses/     # one module per analysis
output/         # generated visualizations
```

## Data

The scraper pulls complete play-by-play from ESPN's public APIs for every tournament game — shot coordinates, score state, possession, timeouts, attendance, win probability, and 40+ other fields per play. Data covers 2009-2025 (no 2020 tournament).

Scrape it yourself:

```bash
python scraping/scrape_espn_pbp.py
```
