# Load test (Locust)

Tests only **our own** deployment. Every virtual user sends one real dev sentence (encoder marks + up to 8 real
candidates) to `POST /v1/select`, waits 1 to 2 s, and repeats.

## Where to run it

The load generator must not be the bottleneck. Two free options:

* **Kaggle notebook (recommended)**: CPU session, Internet on. Upload this folder as a dataset (or clone the repo),
  then run the commands below in a cell with `!` in front.
* **Your laptop**: `pip install locust pandas matplotlib`. A laptop can usually drive a few hundred users.

Set your app URL and API key first:

```bash
export HOST=https://YOUR-APP.REGION.azurecontainerapps.io
export API_KEY=the-key-you-set-in-API_KEYS
mkdir -p results
```

## 1. Step test: find the maximum concurrent users

Starts at 5 users and adds 5 every 60 s up to 300. It stops early if a step has more than 5% errors or a p95 above
5 s. On a 1 to 2 vCPU free plan, expect 10 to 30 minutes.

```bash
locust -f locustfile.py --host $HOST --headless --csv results/step --csv-full-history --html results/step.html
python analyze.py results/step --p95-limit-ms 1000
```

Change the steps with environment variables, e.g. `STEP_USERS=10 STEP_SECONDS=60 MAX_USERS=600`.

Output: `results/steps_summary.csv` (one row per step), `results/max_users.json` (the answer), `results/step_test.png`
(latency, throughput and errors against users). The answer is the highest step **before the first failing step**
that kept p95 at or under the limit with under 1% errors.

## 2. Failure test: switch the model off under load

Constant 50 users for 6 minutes. At minute 2 switch the model off, at minute 4 switch it back on.

Run the app with **exactly one replica** during this test, because the admin switch acts on the replica that
receives it.

```bash
FAILURE_TEST=1 FAILURE_USERS=50 FAILURE_SECONDS=360 MODES_FILE=results/modes.csv \
  locust -f locustfile.py --host $HOST --headless --csv results/failure --csv-full-history --html results/failure.html
```

In a second terminal, at about 2:00 and 4:00:

```bash
curl -X POST $HOST/admin/model -H "X-Admin-Key: $ADMIN_KEY" -H "content-type: application/json" -d '{"enabled": false}'
curl -X POST $HOST/admin/model -H "X-Admin-Key: $ADMIN_KEY" -H "content-type: application/json" -d '{"enabled": true}'
```

Then:

```bash
python analyze.py results/failure --failure --modes results/modes.csv --events "120:model off,240:model on"
```

Expected: errors stay at about 0% and the answers switch from `scorer` to `fallback_filter_first` while the model is
off. Output: `results/failure_summary.json`, `results/failure_test.png`.

## Keep as evidence

The whole `results/` folder (raw Locust CSVs and HTML reports), plus screenshots of the Azure portal's
*Metrics* page for the app (requests, replica count, CPU) during both tests.
