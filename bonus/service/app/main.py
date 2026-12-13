"""PlainIdiom API: Model 3 (RAG + best-pick) as one component of a cloud service.

Endpoints
  POST /v1/select     the model: filter + scorer pick the best of the given candidates (load-tested endpoint)
  POST /v1/rewrite    full pipeline: cache -> stored answer -> generator -> filter + scorer
  POST /v1/jobs       queue for slow work (whole documents); GET /v1/jobs/{id} for the result
  GET  /healthz       liveness: the process answers
  GET  /readyz        readiness: ready to take traffic (also in fallback mode), reports the model state
  GET  /metrics       Prometheus-format counters and latency histograms
  POST /admin/model   switch the model off/on or slow it down on this replica (failure test), needs ADMIN_KEY

Fallback chain when the model is down, slow or failing:
  scorer -> "first candidate that passes the filter" (measured on dev: 72.48 vs 74.40 with the scorer)
  generator -> stored answer for known sentences -> 503 + the request is queued for a retry
"""
import asyncio
import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .config import settings
from .generator import GeneratorUnavailable, generator
from .metrics import metrics
from .scorer import ScorerUnavailable, scorer
from .store import LRUCache, store
from .textcheck import filter_candidates, spans
from .ui import PAGE

logging.basicConfig(level=logging.INFO, format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')
log = logging.getLogger("api")
REPLICA = uuid.uuid4().hex[:8]
cache = LRUCache(settings.cache_size)
JOBS: dict[str, dict] = {}
job_queue: asyncio.Queue | None = None


# ---------------- request / response models ----------------
class SelectRequest(BaseModel):
    marked: str = Field(..., description="source sentence; mark the idiom with [[ ]] or leave it unmarked to find it automatically")
    lang: str = Field(..., min_length=2, max_length=3)
    candidates: list[str] = Field(..., min_length=1)


class RewriteRequest(BaseModel):
    marked: str
    lang: str = Field(..., min_length=2, max_length=3)


class JobRequest(BaseModel):
    items: list[RewriteRequest] = Field(..., min_length=1)


# ---------------- security: API keys, rate limit, input limits ----------------
BUCKETS: dict[str, list[float]] = {}


def check_key(x_api_key: str | None = Header(default=None)):
    if settings.api_keys and x_api_key not in settings.api_keys:
        metrics.inc("rejected_total", reason="auth")
        raise HTTPException(401, "missing or wrong X-API-Key")
    if settings.rate_per_key > 0:
        now = time.monotonic()
        tokens, last = BUCKETS.get(x_api_key or "-", [settings.rate_per_key * 2, now])
        tokens = min(settings.rate_per_key * 2, tokens + (now - last) * settings.rate_per_key)
        if tokens < 1:
            metrics.inc("rejected_total", reason="rate")
            raise HTTPException(429, "rate limit")
        BUCKETS[x_api_key or "-"] = [tokens - 1, now]
    return x_api_key


def check_input(marked: str, lang: str, candidates: list[str] | None = None):
    if len(marked) > settings.max_chars:
        raise HTTPException(413, f"sentence longer than {settings.max_chars} characters")
    if not marked.strip():
        raise HTTPException(422, "write a sentence")
    if candidates is not None:
        if len(candidates) > settings.max_candidates:
            raise HTTPException(413, f"at most {settings.max_candidates} candidates")
        if any(len(c) > settings.max_chars * 2 for c in candidates):
            raise HTTPException(413, "candidate too long")


# ---------------- idiom marks: from the user, or found automatically ----------------
FOUND: dict[tuple, str | None] = {}      # small cache of found idioms (sentence -> marked sentence)


async def ensure_marked(sentence: str, lang: str) -> tuple[str, str]:
    """Return (marked sentence, "user" or "auto"). Unmarked input goes through the idiom finder."""
    if spans(sentence):
        return sentence, "user"
    key = (lang.upper(), sentence.strip())
    if key not in FOUND:
        try:
            FOUND[key] = await generator.find_idiom(sentence.strip(), lang)
        except GeneratorUnavailable:
            metrics.inc("idiom_finder_total", result="unavailable")
            raise HTTPException(422, "the automatic idiom finder is off (no generator configured): mark the idiom "
                                     "with [[ ]], e.g. 'He [[kicked the bucket]] yesterday.'")
        if len(FOUND) > 5000:
            FOUND.pop(next(iter(FOUND)))
    marked = FOUND[key]
    if not marked:
        FOUND.pop(key, None)            # do not keep failures: the next try may succeed
        metrics.inc("idiom_finder_total", result="not_found")
        raise HTTPException(422, "no idiom found in this sentence; if there is one, mark it with [[ ]]")
    metrics.inc("idiom_finder_total", result="found")
    return marked, "auto"


# ---------------- the model step: filter + scorer, with fallback ----------------
async def pick(marked: str, lang: str, candidates: list[str]) -> dict:
    passed, report = filter_candidates(marked, candidates, lang)
    mode, scores, reason = "scorer", None, ""
    try:
        t0 = time.perf_counter()
        all_scores = await scorer.score(marked, [candidates[i] for i in passed])
        metrics.observe("scorer_wait_seconds", time.perf_counter() - t0)
        scores = dict(zip(passed, all_scores))
        best = max(passed, key=lambda i: (scores[i], -i))
    except ScorerUnavailable as e:
        mode, reason, best = "fallback_filter_first", str(e), passed[0]
    metrics.inc("picks_total", mode=mode)
    return {"answer": candidates[best], "index": best, "mode": mode, "fallback_reason": reason,
            "scores": [round(scores[i], 4) if scores and i in scores else None for i in range(len(candidates))],
            "filter": report}


async def rewrite_one(marked: str, lang: str) -> dict:
    lang = lang.upper()
    key = (lang, hashlib.sha1(marked.encode()).hexdigest())
    hit = cache.get(key)
    if hit:
        metrics.inc("cache_total", result="hit")
        return {**hit, "source": "cache"}
    metrics.inc("cache_total", result="miss")
    try:
        cands = await generator.candidates(marked, lang)
    except GeneratorUnavailable as e:
        stored = store.lookup(lang, marked)
        if stored:
            metrics.inc("generator_fallback_total", result="stored_answer")
            return {"answer": stored, "mode": "stored_answer", "source": "store", "fallback_reason": str(e)}
        metrics.inc("generator_fallback_total", result="none")
        raise
    out = await pick(marked, lang, cands)
    out["candidates"] = cands
    if out["mode"] == "scorer":            # cache only full-quality answers
        cache.put(key, out)
    return {**out, "source": "generator"}


# ---------------- queue for slow requests ----------------
async def job_worker():
    while True:
        job_id = await job_queue.get()
        job = JOBS.get(job_id)
        if not job:
            continue
        job["status"] = "running"
        for i, item in enumerate(job["items"]):
            for attempt in range(3):                       # retries with backoff
                try:
                    marked, how = await ensure_marked(item["marked"], item["lang"])
                    job["results"][i] = {**await rewrite_one(marked, item["lang"]), "marked": marked,
                                         "idiom_marked_by": how}
                    break
                except Exception as e:
                    job["results"][i] = {"error": str(e)[:200]}
                    await asyncio.sleep(2 ** attempt)
        job["status"] = "done"
        job["finished"] = time.time()


def new_job(items: list[dict]) -> str:
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"status": "queued", "items": items, "results": [None] * len(items), "created": time.time()}
    job_queue.put_nowait(job_id)
    return job_id


# ---------------- app ----------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global job_queue
    n = store.load(settings.store_path)
    await asyncio.get_running_loop().run_in_executor(None, scorer.load)
    await scorer.start()
    await generator.start()
    job_queue = asyncio.Queue()
    workers = [asyncio.create_task(job_worker()) for _ in range(settings.job_workers)]
    log.info("replica %s ready: %d stored answers, scorer %s, generator %s", REPLICA, n, scorer.state(),
             "on" if generator.configured else "off")
    yield
    for w in workers:
        w.cancel()
    await scorer.stop()
    await generator.stop()


app = FastAPI(title="PlainIdiom API (Model 3: RAG + best-pick)", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
        status = response.status_code
    except Exception:
        status = 500
        log.exception("unhandled error")
        response = JSONResponse({"detail": "internal error"}, status_code=500)
    path = request.scope.get("route").path if request.scope.get("route") else "other"
    metrics.observe("request_seconds", time.perf_counter() - t0, path=path)
    metrics.inc("requests_total", path=path, status=str(status))
    response.headers["X-Replica"] = REPLICA
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home():
    """Demo page for people; it calls /v1/select and /v1/rewrite on the same address."""
    return HTMLResponse(PAGE)


@app.get("/healthz")
async def healthz():
    return {"status": "alive", "replica": REPLICA}


@app.get("/readyz")
async def readyz():
    # Ready even when the model is down: the fallback still answers, so the replica should keep its traffic.
    return {"status": "ready", "replica": REPLICA, "model": scorer.state(), "load_error": scorer.load_error,
            "generator": "on" if generator.configured else "off", "stored_answers": len(store.answers)}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics_endpoint():
    return metrics.render()


@app.post("/v1/select")
async def select(req: SelectRequest, _=Depends(check_key)):
    check_input(req.marked, req.lang, req.candidates)
    marked, how = await ensure_marked(req.marked, req.lang)
    return {**await pick(marked, req.lang.upper(), req.candidates), "marked": marked, "idiom_marked_by": how}


@app.post("/v1/rewrite")
async def rewrite(req: RewriteRequest, _=Depends(check_key)):
    check_input(req.marked, req.lang)
    marked, how = await ensure_marked(req.marked, req.lang)
    try:
        return {**await rewrite_one(marked, req.lang), "marked": marked, "idiom_marked_by": how}
    except GeneratorUnavailable as e:
        job_id = new_job([{"marked": marked, "lang": req.lang}])
        return JSONResponse(status_code=503, headers={"Retry-After": "30"},
                            content={"detail": f"rewriting is temporarily unavailable ({e}); queued for retry",
                                     "job_id": job_id})


@app.post("/v1/jobs", status_code=202)
async def create_job(req: JobRequest, _=Depends(check_key)):
    if len(req.items) > settings.job_max_items:
        raise HTTPException(413, f"at most {settings.job_max_items} sentences per job")
    for it in req.items:
        check_input(it.marked, it.lang)
    return {"job_id": new_job([it.model_dump() for it in req.items])}


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: str, _=Depends(check_key)):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job (jobs live in memory on one replica; see the design document)")
    return {"status": job["status"], "results": job["results"]}


class AdminRequest(BaseModel):
    enabled: bool | None = None
    extra_delay_ms: int | None = None


@app.post("/admin/model")
async def admin_model(req: AdminRequest, x_admin_key: str | None = Header(default=None)):
    if not settings.admin_key or x_admin_key != settings.admin_key:
        raise HTTPException(403, "admin key required")
    if req.enabled is not None:
        scorer.enabled = req.enabled
    if req.extra_delay_ms is not None:
        scorer.extra_delay_ms = max(0, req.extra_delay_ms)
    log.warning("admin: model enabled=%s extra_delay_ms=%s", scorer.enabled, scorer.extra_delay_ms)
    return {"replica": REPLICA, "model": scorer.state(), "extra_delay_ms": scorer.extra_delay_ms}
