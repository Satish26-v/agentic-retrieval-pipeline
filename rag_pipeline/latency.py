"""Latency measurement for the query path.

Percentiles, not averages: the production target for this pipeline is
a p95 under 2 seconds, because the average hides exactly the tail that
users feel. ``measure`` runs the agent over a question list and reports
p50 / p95 / p99 / max in milliseconds.

Note: numbers produced locally (offline embedder, in-memory store,
extractive stand-in) measure this code, not the production deployment;
the production figure — p95 < 2s across 1,000+ queries — was measured
against the live pgvector + LLM stack.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .agent import RetrievalAgent


@dataclass(frozen=True)
class LatencyReport:
    queries: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def to_dict(self) -> dict:
        return {
            "queries": self.queries,
            "p50_ms": round(self.p50_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
            "max_ms": round(self.max_ms, 2),
        }


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round(pct / 100 * len(sorted_values) - 0.5)))
    return sorted_values[max(idx, 0)]


def measure(agent: RetrievalAgent, questions: list[str]) -> LatencyReport:
    samples: list[float] = []
    for question in questions:
        started = time.perf_counter()
        agent.run(question)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return LatencyReport(
        queries=len(samples),
        p50_ms=_percentile(samples, 50),
        p95_ms=_percentile(samples, 95),
        p99_ms=_percentile(samples, 99),
        max_ms=samples[-1] if samples else 0.0,
    )
