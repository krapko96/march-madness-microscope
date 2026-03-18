"""CLI entry point for the analysis framework.

Usage examples:
    python -m analysis --list
    python -m analysis --run choke_clock
    python -m analysis --run all
    python -m analysis --run all --years 2015-2025
    python -m analysis --run three_point_gamble --years 2018,2019,2022
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import analysis.analyses  # noqa: F401 — side-effect import registers all subclasses
from analysis.base import Analysis
from analysis.data_loader import load
from analysis.plotting import apply_theme


def _parse_years(value: str) -> list[int]:
    """Parse a year specification into a list of ints.

    Supported formats:
        2020          -> [2020]
        2015-2025     -> [2015, 2016, ..., 2025]
        2018,2019,22  -> [2018, 2019, 2022]  (2-digit years prefixed with 20)
    """
    value = value.strip()
    if "-" in value and "," not in value:
        parts = value.split("-")
        if len(parts) == 2:
            start, end = int(parts[0]), int(parts[1])
            return list(range(start, end + 1))
    if "," in value:
        years = []
        for part in value.split(","):
            y = int(part.strip())
            if y < 100:
                y += 2000
            years.append(y)
        return years
    y = int(value)
    if y < 100:
        y += 2000
    return [y]


def _cmd_list() -> None:
    rows = Analysis.list_registered()
    if not rows:
        print("No analyses registered.")
        return

    slug_w = max(len(r["slug"]) for r in rows)
    title_w = max(len(r["title"]) for r in rows)
    header = f"  {'SLUG':<{slug_w}}  {'TITLE':<{title_w}}  DESCRIPTION"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        print(f"  {r['slug']:<{slug_w}}  {r['title']:<{title_w}}  {r['description']}")


def _cmd_run(slugs: list[str], years: list[int] | None, output_dir: Path) -> None:
    apply_theme()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data{' for years ' + str(years) if years else ''}…")
    data = load(years=years)
    print(
        f"Loaded {len(data.schedule):,} games and {len(data.plays):,} plays.\n"
    )

    if slugs == ["all"]:
        analyses = Analysis.all()
    else:
        analyses = [Analysis.get(slug) for slug in slugs]

    for analysis in analyses:
        print(f"Running: {analysis.title} [{analysis.slug}]")
        try:
            fig = analysis.run(data)
            out_path = output_dir / f"{analysis.slug}.png"
            fig.savefig(out_path)
            print(f"  Saved → {out_path}")
            import matplotlib.pyplot as plt
            plt.close(fig)
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis",
        description="March Madness Microscope — analysis runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            examples:
              python -m analysis --list
              python -m analysis --run choke_clock
              python -m analysis --run all
              python -m analysis --run choke_clock three_point_gamble
              python -m analysis --run all --years 2015-2025
            """
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--list",
        action="store_true",
        help="List all registered analyses",
    )
    group.add_argument(
        "--run",
        nargs="+",
        metavar="SLUG",
        help="Run one or more analyses by slug, or 'all'",
    )
    parser.add_argument(
        "--years",
        type=_parse_years,
        metavar="SPEC",
        help="Year filter: single year, range (2015-2025), or comma-list (2018,2019)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        metavar="DIR",
        help="Directory for saved plots (default: output/)",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.list:
        _cmd_list()
    elif args.run:
        _cmd_run(
            slugs=args.run,
            years=args.years,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
