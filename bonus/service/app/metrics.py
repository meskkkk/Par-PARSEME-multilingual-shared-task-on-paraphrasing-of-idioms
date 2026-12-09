"""Tiny in-process metrics in the Prometheus text format (GET /metrics).

Azure Container Apps already records requests, replicas, CPU and memory; these add what only the service knows:
how often the fallback answered, cache hits, latency per endpoint and the scorer's batch sizes.
"""
import threading
from collections import defaultdict

BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counters = defaultdict(float)
        self.hist = defaultdict(lambda: [0] * (len(BUCKETS) + 1))
        self.hist_sum = defaultdict(float)

    @staticmethod
    def _key(name, labels):
        return (name, tuple(sorted((labels or {}).items())))

    def inc(self, name, value=1.0, **labels):
        with self.lock:
            self.counters[self._key(name, labels)] += value

    def observe(self, name, seconds, **labels):
        k = self._key(name, labels)
        with self.lock:
            i = next((j for j, b in enumerate(BUCKETS) if seconds <= b), len(BUCKETS))
            self.hist[k][i] += 1
            self.hist_sum[k] += seconds

    def get(self, name, **labels):
        return self.counters.get(self._key(name, labels), 0.0)

    def render(self) -> str:
        def fmt(labels, extra=()):
            items = list(labels) + list(extra)
            return "{" + ",".join(f'{a}="{b}"' for a, b in items) + "}" if items else ""
        out = []
        with self.lock:
            for (name, labels), v in sorted(self.counters.items()):
                out.append(f"m3_{name}{fmt(labels)} {v}")
            for (name, labels), counts in sorted(self.hist.items()):
                cum = 0
                for b, c in zip(BUCKETS, counts):
                    cum += c
                    out.append(f"m3_{name}_bucket{fmt(labels, [('le', b)])} {cum}")
                cum += counts[-1]
                out.append(f"m3_{name}_bucket{fmt(labels, [('le', '+Inf')])} {cum}")
                out.append(f"m3_{name}_sum{fmt(labels)} {self.hist_sum[(name, labels)]}")
                out.append(f"m3_{name}_count{fmt(labels)} {cum}")
        return "\n".join(out) + "\n"


metrics = Metrics()
