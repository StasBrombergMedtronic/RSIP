from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, Generic, TypeVar

TResult = TypeVar('TResult', bound='MetricResult')


@dataclass(frozen=True)
class MetricResult:
    """Base dataclass for holding metric evaluation payloads."""

    metric_name: str

    def to_serializable(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation of the metric result."""
        return asdict(self)


class Metric(ABC, Generic[TResult]):
    """Common interface for all metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable metric identifier used in reports."""

    @abstractmethod
    def evaluate(self, *args: Any, **kwargs: Any) -> TResult:
        """Run the metric using the provided inputs and return a result object."""


__all__ = ['Metric', 'MetricResult']
