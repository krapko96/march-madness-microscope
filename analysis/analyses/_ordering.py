from __future__ import annotations

import numpy as np
import pandas as pd


def order_game_plays(game_plays: pd.DataFrame) -> pd.DataFrame:
    """Sort one game's plays in chronological order.

    ESPN sequence numbers (`play_id`) are not always monotonic in time, so we
    prefer game clock fields when available and use source row order as a stable
    tiebreaker.
    """
    ordered = game_plays.copy()
    ordered["_row_order"] = np.arange(len(ordered))

    if {"half", "secs_remaining"}.issubset(ordered.columns):
        ordered = ordered.assign(
            _half_sort=ordered["half"].fillna(99),
            _secs_sort=ordered["secs_remaining"].fillna(-1),
        ).sort_values(
            ["_half_sort", "_secs_sort", "_row_order"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        return ordered.drop(columns=["_half_sort", "_secs_sort", "_row_order"]).reset_index(
            drop=True
        )

    if "play_id" in ordered.columns:
        ordered = ordered.sort_values(
            ["play_id", "_row_order"], ascending=[True, True], kind="mergesort"
        )
        return ordered.drop(columns=["_row_order"]).reset_index(drop=True)

    return ordered.sort_values("_row_order", kind="mergesort").drop(
        columns=["_row_order"]
    ).reset_index(drop=True)
