# Deploying the PlainIdiom API for free (no credit card)

Azure for Students refused our university e-mails, so the demo runs on **Railway**. Railway is a container cloud:
its trial needs no credit card, gives a one-time $5 credit for 30 days, and allows up to 1 GB RAM per service on a
shared vCPU. After the trial, the Free plan still gives 0.5 GB RAM and 1 vCPU per service.

The image is built for free on **GitHub Actions** and stored on **GitHub Container Registry**. Railway then runs that
image. Nothing needs to be installed on your laptop.

Time: about 1 hour the first time. The production design in the design document (Azure Container Apps) is
unchanged; the demo runs the same container.

---

## 1. Export the model (Kaggle, about 25 minutes)
1. Import `bonus/notebooks/m3_bonus_export_scorer.ipynb` into Kaggle.
2. Set **GPU T4 x2**, turn **Internet on**, then **Save Version → Save & Run All**.
3. Look at the output of step 10. If it says **USE THE SMALL VERSION**, download the 2 files from
   `outputs/m3/serving_small/`; otherwise download them from `outputs/m3/serving/`:
   * `scorer_int8.onnx`
   * `tokenizer.json`

   Keep them in their own folder on your laptop: both folders use the same file names.

The small version has the same model layers, with the unused rows of the vocabulary removed. It needs about half
the memory, which matters on 0.5 to 1 GB plans.

## 2. Put the model in a GitHub release (too big for the repo itself)
Repo page → **Releases → Draft a new release** → tag `scorer-v1` → drag in the 2 files → **Publish release**.

## 3. Build the image (GitHub Actions, about 5 minutes)
1. Copy `bonus/.github/workflows/bonus-image.yml` to `.github/workflows/bonus-image.yml` at the **root** of the
   repo. GitHub only runs workflows from there.
2. **Actions** tab → **bonus-image** → **Run workflow** → **Run**. Its last step starts the image once and prints
   `/readyz`, as a check.
3. Make the image public: repo page → **Packages** (right side) → **plainidiom** → **Package settings** →
   **Change visibility → Public**.

   If you are not allowed to change it, ask the repo owner to do it.

The image is now `ghcr.io/<repo-owner-lowercase>/plainidiom:latest`.

## 4. Run it on Railway (about 10 minutes)
1. https://railway.com → **Login with GitHub**. Using GitHub gives the full trial; no card is asked.
2. **New Project → Docker Image** → paste `ghcr.io/<repo-owner-lowercase>/plainidiom:latest` → Deploy.
3. Open the service → **Variables** → add:

   | Variable | Value |
   |---|---|
   | `API_KEYS` | a long random string, e.g. from https://www.random.org/strings (this is the key clients send) |
   | `ADMIN_KEY` | another long random string (for the failure test) |
   | `SCORER_WORKERS` | `1` |
   | `BATCH_MAX_PAIRS` | `32` |

4. **Settings → Networking → Generate Domain**. If it asks for a port, enter `8080` and add the variable
   `PORT=8080`. You get an address like `https://plainidiom-production.up.railway.app`.
5. **Settings → Deploy**:
   * **Healthcheck Path** = `/readyz`. A new deployment only gets traffic once it answers, so there is no downtime.
   * **Restart Policy** = On Failure.
   * **Replicas**: 2 if the plan allows it (traffic is load-balanced across them), else 1.
   * **Resource limits**: the maximum the plan allows.

Check it (on your laptop, or in a Kaggle cell with `!` in front):

```bash
HOST=https://<your address>
curl $HOST/readyz            # "model": "ok"
curl -X POST $HOST/v1/select -H "X-API-Key: <API_KEYS value>" -H "content-type: application/json" \
  -d '{"marked":"He [[kicked the bucket]] last year.","lang":"EN","candidates":["He kicked the bucket last year.","He died last year."]}'
```

The answer should have `"mode": "scorer"` and pick "He died last year.".

## 5. Monitoring, alerts and budget
* **Metrics**: service → **Metrics** (CPU, memory, network). Take screenshots during the load tests.
* **Logs**: service → **Logs**. The service writes one JSON line per event, including every fallback.
* **The service's own counters**: `$HOST/metrics` (fallbacks, cache hits, scorer batch sizes, latency per endpoint).
* **Alert (free)**: https://uptimerobot.com (free, no card) → New monitor → HTTP(s) → `$HOST/readyz` every
  5 minutes → alert by e-mail when it is down.
* **Budget**: there is no card on the account, so it can never be charged. The trial stops at its $5 credit. Watch
  **Usage** in the workspace settings.

## 6. Load test and failure test
Run `bonus/notebooks/m3_bonus_loadtest.ipynb` on Kaggle (CPU, Internet on). It needs `HOST`, `API_KEY` and
`ADMIN_KEY`.

For the failure test, set **Replicas = 1** first: the admin switch acts on the replica that receives it.

A slow model can be simulated with `{"extra_delay_ms": 3000}` on `/admin/model`: requests wait for the 2-second
timeout, then the fallback answers.

## 7. Live demo checklist
1. `curl $HOST/readyz`: the model is `ok`.
2. One `/v1/select` call: `"mode": "scorer"`.
3. Model off: `curl -X POST $HOST/admin/model -H "X-Admin-Key: <ADMIN_KEY>" -H "content-type: application/json" -d '{"enabled": false}'`.
   The same `/v1/select` call now answers with `"mode": "fallback_filter_first"`, and there is no error.
4. Model on again (`{"enabled": true}`).
5. Show the load-test graphs, and the Railway Metrics and UptimeRobot screenshots.

## 8. Shut everything down after the demo (required by the rules)
Railway: project → **Settings → Danger → Delete project**. UptimeRobot: delete the monitor. Optionally delete the
`plainidiom` package on GitHub.

---

### Backup: Render (free, no card)
Render → **New → Web Service → Existing image** → the same image → **Free** instance → add the same variables →
**Health Check Path** `/readyz`. Use the **small** model version. Render's free instance is smaller (512 MB RAM) and
sleeps after 15 minutes without traffic, so open `/readyz` once before a test or the demo.

### If the team later gets Azure credits
The same image runs on Azure Container Apps. Create the app from the image with `--cpu 2 --memory 4Gi`,
`--min-replicas 1 --max-replicas 5`, an HTTP scale rule at 30 concurrent requests, and the same variables as
secrets. Azure for Students cannot build images (ACR Tasks), which is why the image comes from GitHub.
