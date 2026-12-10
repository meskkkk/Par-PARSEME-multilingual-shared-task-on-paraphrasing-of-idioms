"""Turn Locust's raw CSV files into the numbers and graphs for the design document.

    python analyze.py results/step                    # step test: max concurrent users + graphs
    python analyze.py results/failure --failure       # failure test: answers over time, model off in the middle

Step test: for every step (one user count), uses the requests made in that step after a 15 s warm-up, and reports
requests per second, p50 and p95 latency and the error rate. "Sustained" = p95 <= P95_LIMIT_MS and errors < 1%.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("prefix", help="the --csv prefix given to locust, e.g. results/step")
ap.add_argument("--p95-limit-ms", type=float, default=2000)
ap.add_argument("--warmup-s", type=float, default=15)
ap.add_argument("--failure", action="store_true")
ap.add_argument("--modes", default="results/modes.csv")
ap.add_argument("--events", default="", help='failure test markers, e.g. "120:model off,240:model on" (seconds)')
args = ap.parse_args()

hist = pd.read_csv(f"{args.prefix}_stats_history.csv")
agg = hist[hist["Name"] == "Aggregated"].copy()
agg["t"] = agg["Timestamp"] - agg["Timestamp"].min()
out = Path(args.prefix).parent

if not args.failure:
    rows = []
    for users, g in agg.groupby("User Count"):
        g = g[g["t"] >= g["t"].min() + args.warmup_s]
        if len(g) < 3 or users == 0:
            continue
        req = g["Total Request Count"].iloc[-1] - g["Total Request Count"].iloc[0]
        fail = g["Total Failure Count"].iloc[-1] - g["Total Failure Count"].iloc[0]
        rows.append({"users": int(users), "rps": round(g["Requests/s"].mean(), 1),
                     "p50_ms": round(g["50%"].median(), 0), "p95_ms": round(g["95%"].median(), 0),
                     "errors_pct": round(100 * fail / req, 2) if req else 0.0, "requests": int(req)})
    steps = pd.DataFrame(rows).sort_values("users")
    steps["sustained"] = (steps.p95_ms <= args.p95_limit_ms) & (steps.errors_pct < 1)
    ok = steps[steps.sustained]
    best = int(ok.users.max()) if len(ok) else 0
    # the answer is the highest step BEFORE the first failing step
    # a failing FIRST step followed by passing steps is the cold start (first calls after a restart are slow);
    # it is reported separately and does not end the search
    cold_start = None
    if len(steps) > 1 and not steps.sustained.iloc[0] and steps.sustained.iloc[1]:
        cold_start = int(steps.users.iloc[0])
    later = steps if cold_start is None else steps.iloc[1:]
    first_bad = later[~later.sustained].users.min() if (~later.sustained).any() else None
    if first_bad is not None:
        below = ok[ok.users < first_bad]
        best = int(below.users.max()) if len(below) else 0
    steps.to_csv(out / "steps_summary.csv", index=False)
    print(steps.to_string(index=False))
    summary = {"max_concurrent_users": best, "p95_limit_ms": args.p95_limit_ms, "error_limit_pct": 1.0,
               "at_max": ok[ok.users == best].to_dict("records")[0] if best else None,
               "first_failing_step": None if first_bad is None else int(first_bad),
               "cold_start_step": cold_start, "reached_max_step": first_bad is None}
    json.dump(summary, open(out / "max_users.json", "w"), indent=1)
    print("\nMAX CONCURRENT USERS:", json.dumps(summary, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(steps.users, steps.p95_ms, "o-", label="p95"); ax[0].plot(steps.users, steps.p50_ms, "o-", label="p50")
    ax[0].axhline(args.p95_limit_ms, color="red", ls="--", label=f"limit {args.p95_limit_ms:.0f} ms")
    ax[0].set(xlabel="concurrent users", ylabel="latency (ms)", title="Latency"); ax[0].legend()
    ax[1].plot(steps.users, steps.rps, "o-"); ax[1].set(xlabel="concurrent users", ylabel="requests / s", title="Throughput")
    ax[2].plot(steps.users, steps.errors_pct, "o-", color="darkred"); ax[2].axhline(1, color="red", ls="--")
    ax[2].set(xlabel="concurrent users", ylabel="errors (%)", title="Errors")
    for a in ax:
        if best:
            a.axvline(best, color="green", ls=":", label="max sustained")
        a.grid(alpha=.3)
    fig.suptitle(f"Step load test: max {best} concurrent users at p95 <= {args.p95_limit_ms:.0f} ms and < 1% errors")
    fig.tight_layout(); fig.savefig(out / "step_test.png", dpi=150)
    print("graph:", out / "step_test.png")
else:
    modes = pd.read_csv(args.modes)
    modes["t"] = modes.timestamp - agg["Timestamp"].min()
    per = modes.pivot_table(index="t", columns="mode", values="count", aggfunc="sum").fillna(0)
    per = per.rolling(5, min_periods=1).mean()
    total = hist[hist["Name"] == "Aggregated"]
    req, fail = total["Total Request Count"].iloc[-1], total["Total Failure Count"].iloc[-1]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for col in per.columns:
        ax[0].plot(per.index, per[col], label=col)
    ax[0].set(ylabel="answers / s (5 s average)", title="Failure test: how requests were answered"); ax[0].legend()
    ax[1].plot(agg.t, agg["95%"], label="p95"); ax[1].plot(agg.t, agg["50%"], label="p50")
    ax[1].set(xlabel="seconds since start", ylabel="latency (ms)"); ax[1].legend()
    for a in ax:
        a.grid(alpha=.3)
        for ev in filter(None, args.events.split(",")):
            sec, label = ev.split(":", 1)
            a.axvline(float(sec), color="black", ls="--")
            a.text(float(sec), a.get_ylim()[1] * 0.95, " " + label, va="top")
    fig.tight_layout(); fig.savefig(out / "failure_test.png", dpi=150)
    result = {"requests": int(req), "failures": int(fail), "errors_pct": round(100 * fail / max(req, 1), 3),
              "answers_by_mode": modes.groupby("mode")["count"].sum().astype(int).to_dict()}
    json.dump(result, open(out / "failure_summary.json", "w"), indent=1)
    print(json.dumps(result, indent=1)); print("graph:", out / "failure_test.png")
