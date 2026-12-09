# Project bonus: PlainIdiom, Model 3 deployed as a cloud service

A hypothetical startup, **PlainIdiom**, rewrites idioms into plain language in 13 languages. Our **Model 3**
(filter + scorer trained on human ratings) is one component of its cloud pipeline: it picks the best of several
candidate rewrites.

| Folder / file | What it is |
|---|---|
| `notebooks/m3_bonus_export_scorer.ipynb` | Kaggle (GPU): trains the scorer on all 1,506 ratings and exports int8 ONNX versions for CPU serving: full, and small (pruned vocabulary) for free plans with 0.5 to 1 GB RAM |
| `service/` | The API: FastAPI + onnxruntime. Filter, scorer with micro-batching, fallback, cache, job queue, health checks, metrics, API keys. `Dockerfile` included |
| `.github/workflows/bonus-image.yml` | Builds the image for free on GitHub Actions (copy it to `.github/workflows/` at the repo root) |
| `DEPLOY.md` | Step-by-step free deployment (no credit card) on Railway, with monitoring, alerts, failure test and shutdown; Render as backup; Azure Container Apps if credits come later |
| `loadtest/` | Locust step test and failure test, real dev requests (`requests.jsonl`), `analyze.py` for the graphs |
| `notebooks/m3_bonus_loadtest.ipynb` | Kaggle (CPU): runs both load tests against the deployed app, and switches the model off and on by itself |
| `docs/` | Design document (Word + PDF): architecture, decisions, failure handling, load test, cost, business plan |

## Order of work
1. Run `m3_bonus_export_scorer` on Kaggle and download `scorer_int8.onnx` + `tokenizer.json`.
2. Follow `DEPLOY.md`: GitHub release → GitHub Actions image → Railway.
3. Run `m3_bonus_loadtest` on Kaggle and keep its `results/` folder as evidence.
4. Fill the highlighted values in the design document with the results, insert the 2 graphs, and export it to PDF.
5. Live demo (DEPLOY.md, step 7), then **delete the resource group**.

## Run the service locally (optional)
```bash
cd service
pip install -r requirements.txt
# put scorer_int8.onnx and tokenizer.json in service/model/
MODEL_DIR=model STORE_PATH=data/answers.json.gz ADMIN_KEY=dev uvicorn app.main:app --port 8000
curl localhost:8000/readyz
```
