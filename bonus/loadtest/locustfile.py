"""Load test for the PlainIdiom API (Model 3 as a cloud component).

Each virtual user is one person using the product: they send one sentence with its candidate rewrites to
POST /v1/select (the model: filter + scorer), wait 1 to 2 seconds (reading the answer), and send the next one.
The 1,601 requests in requests.jsonl are the team's real dev sentences with the idiom marks from the encoder finder
and 4 real candidate rewrites from Models 2 and 3 (the product asks the LLM for 4 per rewrite;
change with CANDIDATES).

Step load (default): start at 5 users, add 5 every 60 s, until 300 users or until the system clearly fails
(more than 5% errors over a full step, or p95 latency above 5 s), whichever comes first. analyze.py then reports the highest step that kept
p95 latency under the limit with under 1% errors.

    locust -f locustfile.py --host https://YOUR-APP.azurecontainerapps.io --headless \
           --csv results/step --csv-full-history --html results/step.html

Failure test (model switched off in the middle): see README.md, it uses FAILURE_TEST=1 (constant users).
"""
import csv
import json
import os
import random
import time
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, events, task

HERE = Path(__file__).parent
REQUESTS = [json.loads(l) for l in open(HERE / "requests.jsonl", encoding="utf-8")]
API_KEY = os.getenv("API_KEY", "")
STEP_USERS = int(os.getenv("STEP_USERS", "5"))
STEP_SECONDS = int(os.getenv("STEP_SECONDS", "60"))
MAX_USERS = int(os.getenv("MAX_USERS", "300"))
STOP_ERROR_RATE = float(os.getenv("STOP_ERROR_RATE", "0.05"))
STOP_P95_MS = float(os.getenv("STOP_P95_MS", "5000"))     # also stop when the system is clearly overloaded
FAILURE_TEST = os.getenv("FAILURE_TEST", "0") == "1"
CANDIDATES = int(os.getenv("CANDIDATES", "4"))           # the product asks the LLM for 4 candidates per rewrite
FAILURE_USERS = int(os.getenv("FAILURE_USERS", "50"))
FAILURE_SECONDS = int(os.getenv("FAILURE_SECONDS", "360"))
MODES_FILE = Path(os.getenv("MODES_FILE", "results/modes.csv"))
PER_PROCESS = os.getenv("MODES_PER_PROCESS") == "1"     # with --processes, every worker writes its own file

# per-second count of how each request was answered (scorer / fallback / error), for the failure-test graph
MODE_COUNTS: dict[tuple[int, str], int] = {}


def count_mode(mode: str):
    key = (int(time.time()), mode)
    MODE_COUNTS[key] = MODE_COUNTS.get(key, 0) + 1


@events.test_stop.add_listener
@events.quitting.add_listener
def save_modes(environment, **kwargs):
    if not MODE_COUNTS:                           # a process with no requests (the master) writes nothing
        return
    path = MODES_FILE.with_name(f"{MODES_FILE.stem}_{os.getpid()}.csv") if PER_PROCESS else MODES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "mode", "count"])
        for (ts, mode), n in sorted(MODE_COUNTS.items()):
            w.writerow([ts, mode, n])


class Reader(HttpUser):
    wait_time = between(1, 2)

    @task
    def select(self):
        q = random.choice(REQUESTS)
        body = {"marked": q["marked"], "lang": q["lang"], "candidates": q["candidates"][:CANDIDATES]}
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        with self.client.post("/v1/select", json=body, headers=headers, name="/v1/select",
                              catch_response=True, timeout=30) as r:
            if r.status_code != 200:
                count_mode("error")
                r.failure(f"HTTP {r.status_code}")
                return
            try:
                js = r.json()
                mode = js.get("mode", "?")
                if js.get("source") == "cache":       # answered from the LRU cache, the model did not run
                    mode += "+cache"
            except ValueError:
                count_mode("error")
                r.failure("not JSON")
                return
            count_mode(mode)
            r.success()


class StepLoad(LoadTestShape):
    """Raise the load in steps until MAX_USERS or until a step has more than STOP_ERROR_RATE errors."""

    def __init__(self):
        super().__init__()
        self.last_step, self.last_req, self.last_fail = -1, 0, 0

    def tick(self):
        t = self.get_run_time()
        if FAILURE_TEST:
            return (FAILURE_USERS, FAILURE_USERS) if t < FAILURE_SECONDS else None
        step = int(t // STEP_SECONDS)
        if step != self.last_step:                       # a step just ended: was it a clear failure?
            total = self.runner.stats.total
            req, fail = total.num_requests - self.last_req, total.num_failures - self.last_fail
            if self.last_step >= 0 and req > 0 and fail / req > STOP_ERROR_RATE:
                print(f"Stopping: {fail}/{req} errors in the step with {(self.last_step + 1) * STEP_USERS} users")
                return None
            p95 = total.get_current_response_time_percentile(0.95) or 0
            if self.last_step >= 0 and p95 > STOP_P95_MS:
                print(f"Stopping: p95 {p95:.0f} ms in the step with {(self.last_step + 1) * STEP_USERS} users")
                return None
            self.last_step, self.last_req, self.last_fail = step, total.num_requests, total.num_failures
        users = (step + 1) * STEP_USERS
        if users > MAX_USERS:
            return None
        return users, STEP_USERS
