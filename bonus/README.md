# Project bonus: PlainIdiom, Model 3 deployed as a cloud service

A hypothetical startup, **PlainIdiom**, rewrites idioms into plain language in 13 languages. Our **Model 3**
(filter + scorer trained on human ratings) is one component of its cloud pipeline: it picks the best of several
candidate rewrites.

Live demo: https://plainidiom-production.up.railway.app (web page; API key needed). For new sentences a free hosted
LLM (gpt-oss-120b on Groq) writes 4 candidates and our scorer picks the best. Our evaluated system used 34
candidates from Qwen3-8B and Qwen2.5-Omni-7B on GPUs (74.40); the live demo's quality was not measured.

| Folder / file | What it is |
|---|---|
| `notebooks/m3_bonus_export_scorer.ipynb` | Kaggle (GPU): trains the scorer on all 1,506 ratings and exports compressed ONNX versions for CPU serving; the chosen one (small vocabulary, 8-bit weights) is 191 MB, Spearman 0.9993 with the full model |
| `service/` | The API: FastAPI + onnxruntime. Web demo page, generator (any OpenAI-compatible LLM), filter, scorer with micro-batching, fallback, cache, job queue, health checks, metrics, API keys. `Dockerfile` included |
| `.github/workflows/bonus-image.yml` | Builds the image for free on GitHub Actions (in `.github/workflows/` at the repo root) |
| `DEPLOY.md` | Step-by-step free deployment (no credit card) on Railway, turning on the free generator (Groq), monitoring, alerts, failure test and shutdown; Render as backup; Azure Container Apps if credits come later |
| `loadtest/` | Locust step test and failure test, real dev requests (`requests.jsonl`), `analyze.py` for the graphs |
| `.github/workflows/bonus-loadtest.yml` | Runs the step test and failure test with Locust from GitHub Actions (used for the four runs in `loadtest/results/`) |
| `notebooks/m3_bonus_loadtest.ipynb` | First version of the load test for Kaggle (Kaggle cancels heavy outside traffic, so GitHub Actions was used) |
| `docs/` | Design document (Word + PDF): architecture, decisions, failure handling, load test, cost, business plan |
| `PlainIdiom_demo.mp4` | Demo video |

## Order of work
1. Run `m3_bonus_export_scorer` on Kaggle and download `scorer.onnx` + `tokenizer.json`.
2. Follow `DEPLOY.md`: GitHub release → GitHub Actions image → Railway → generator (Groq).
3. Run the bonus-loadtest workflow and keep its results as evidence (`loadtest/results/`).
4. Live demo (DEPLOY.md, step 7), then **delete the Railway project and the Groq key** (DEPLOY.md, step 8).

## Run the service locally (optional)
```bash
cd service
pip install -r requirements.txt
# put scorer.onnx and tokenizer.json in service/model/
MODEL_DIR=model STORE_PATH=data/answers.json.gz ADMIN_KEY=dev uvicorn app.main:app --port 8000
curl localhost:8000/readyz
```
