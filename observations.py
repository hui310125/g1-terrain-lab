"""Reproduce synthetic errors at the input of the 50 Hz navigation network."""
from collections import deque
from dataclasses import dataclass

from walk import NAV_FIELDS


@dataclass(frozen=True)
class ObservationCase:
    gate_y_bias_m: float = 0.
    delay_ms: int = 0
    outage_ms: int = 0


CASES = {
    "clean": ObservationCase(),
    "gate-left-10cm": ObservationCase(gate_y_bias_m=.10),
    "gate-right-10cm": ObservationCase(gate_y_bias_m=-.10),
    "gate-left-20cm": ObservationCase(gate_y_bias_m=.20),
    "gate-right-20cm": ObservationCase(gate_y_bias_m=-.20),
    "delay-100ms": ObservationCase(delay_ms=100),
    "delay-300ms": ObservationCase(delay_ms=300),
    "delay-600ms": ObservationCase(delay_ms=600),
    "outage-200ms": ObservationCase(outage_ms=200),
    "outage-600ms": ObservationCase(outage_ms=600),
}
OUTAGE_START_MS = 1500


class ObservationStream:
    """Create one stream per episode. The policy sees only delivered observations."""
    def __init__(self, case, control_period_s):
        self.case = case
        self.period_ms = 1000 * control_period_s
        self.delay = self.ticks(case.delay_ms)
        self.outage_start = self.ticks(OUTAGE_START_MS)
        self.outage_end = self.outage_start + self.ticks(case.outage_ms)
        self.queue = deque(maxlen=self.delay + 1)
        self.tick = 0
        self.dropped = 0
        self.max_age_ticks = 0
        self.last = None
        self.dy_index = NAV_FIELDS.index("gate_dy_m")

    def ticks(self, ms):
        n = round(ms / self.period_ms)
        if abs(n * self.period_ms - ms) > 1e-6:
            raise ValueError(f"{ms} ms must be a whole number of navigation periods")
        return n

    def measure(self, truth):
        measured = truth.copy()
        measured[self.dy_index] += self.case.gate_y_bias_m
        self.queue.append((self.tick, measured))
        if self.outage_start <= self.tick < self.outage_end:
            self.dropped += 1
        else:
            self.last = self.queue[0]
        source_tick, delivered = self.last
        self.max_age_ticks = max(self.max_age_ticks, self.tick - source_tick)
        self.tick += 1
        return delivered
