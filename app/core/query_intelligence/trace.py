"""Records how a query was processed, for logs and the chat response metadata."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field


@dataclass
class TraceStep:
    """One stage of query processing, as it actually ran."""

    step: str
    method: str
    status: str = "completed"  # "completed", "skipped" or "fallback"
    duration_ms: float = 0.0
    details: dict = field(default_factory=dict)  # Must be JSON serializable


@dataclass
class ProcessingTrace:
    """The ordered steps taken to answer one query."""

    steps: list[TraceStep] = field(default_factory=list)

    @contextmanager
    def step(self, name: str, method: str) -> Iterator[TraceStep]:
        """Time a step. The caller can update the yielded step with its outcome."""
        step = TraceStep(step=name, method=method)
        start = time.perf_counter()
        try:
            yield step
        finally:
            step.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.steps.append(step)

    def used(self, method: str) -> bool:
        """Return whether the method ran and did not fall back."""
        return any(
            step.method == method and step.status == "completed" for step in self.steps
        )

    @property
    def search_type(self) -> str | None:
        """Return the search that ran, preferring a fallback so it is noticed."""
        searches = [s for s in self.steps if s.step == "search" and s.method != "hyde"]
        searches.sort(key=lambda step: step.status != "fallback")
        return searches[0].method if searches else None

    def to_dict(self) -> dict:
        """Return the steps and the distinct methods that ran, in order of use."""
        methods = dict.fromkeys(
            step.method for step in self.steps if step.status != "skipped"
        )
        return {
            "methods_used": list(methods),
            "steps": [asdict(step) for step in self.steps],
        }
