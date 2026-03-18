"""Analysis registry population.

Importing this package triggers the registration of all Analysis subclasses
via their `__init_subclass__` hooks. The CLI runner and any other consumer
should import this package before calling Analysis.get() or Analysis.all().

To add a new analysis:
  1. Create analysis/analyses/my_analysis.py with an Analysis subclass.
  2. Add one import line below.
  3. Done — it will appear in --list and be runnable via --run.
"""

from analysis.analyses import (
    cinderalla_second_changes,
    choke_clock,
    crowd_wants_upsets,
    first_to_20_wins,
    garbage_time,
    one_man_wrecking_crew,
    the_mid_range_extinction_event,
    the_timeout_effect,
    where_does_the_time_go,
)

__all__ = [
    "cinderalla_second_changes",
    "choke_clock",
    "crowd_wants_upsets",
    "first_to_20_wins",
    "garbage_time",
    "one_man_wrecking_crew",
    "the_mid_range_extinction_event",
    "the_timeout_effect",
    "where_does_the_time_go",
]
