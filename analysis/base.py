from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import pandas as pd
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from analysis.data_loader import TournamentData


class Analysis(ABC):
    """Base class for all tournament analyses.

    Subclasses must declare three class-level attributes and implement
    two abstract methods. Registration is automatic — no decorator or
    manual list required.

    Class attributes:
        slug:        URL-safe identifier used as the CLI name and output filename.
        title:       Human-readable title displayed in plot headers and --list output.
        description: One-sentence description of what the analysis shows.
    """

    _registry: ClassVar[dict[str, type[Analysis]]] = {}

    slug: ClassVar[str]
    title: ClassVar[str]
    description: ClassVar[str]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "slug"):
            Analysis._registry[cls.slug] = cls

    @abstractmethod
    def analyze(self, data: TournamentData) -> pd.DataFrame:
        """Transform raw tournament data into analysis-ready results.

        Args:
            data: Merged schedule and play-by-play data for all requested years.

        Returns:
            A DataFrame whose schema is defined by the concrete subclass and
            consumed only by its paired `plot()` method.
        """
        ...

    @abstractmethod
    def plot(self, results: pd.DataFrame) -> Figure:
        """Render analysis results into a matplotlib Figure.

        Args:
            results: Output of `analyze()` for this analysis.

        Returns:
            A fully configured Figure ready to be saved or displayed.
        """
        ...

    def run(self, data: TournamentData) -> Figure:
        """Template method: run the full analyze -> plot pipeline."""
        return self.plot(self.analyze(data))

    @classmethod
    def get(cls, slug: str) -> Analysis:
        """Instantiate a registered analysis by slug.

        Raises:
            KeyError: If no analysis with the given slug is registered.
        """
        try:
            return cls._registry[slug]()
        except KeyError:
            available = ", ".join(sorted(cls._registry))
            raise KeyError(
                f"No analysis registered with slug '{slug}'. Available: {available}"
            ) from None

    @classmethod
    def all(cls) -> list[Analysis]:
        """Instantiate all registered analyses, sorted by slug."""
        return [klass() for _, klass in sorted(cls._registry.items())]

    @classmethod
    def list_registered(cls) -> list[dict[str, str]]:
        """Return metadata for all registered analyses, sorted by slug."""
        return [
            {"slug": klass.slug, "title": klass.title, "description": klass.description}
            for _, klass in sorted(cls._registry.items())
        ]
