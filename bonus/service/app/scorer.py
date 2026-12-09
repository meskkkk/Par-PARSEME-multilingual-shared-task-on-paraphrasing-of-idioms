"""Model 3's scorer served on CPU: int8 ONNX + the light `tokenizers` library, with micro-batching.

Requests are queued; a worker takes everything waiting (up to BATCH_MAX_PAIRS pairs, or BATCH_WAIT_MS) and runs
one ONNX call for all of it. Under load this serves many users with few CPU calls. A circuit breaker stops calling
the model after repeated failures, so requests go straight to the fallback instead of waiting.
"""
import asyncio
import logging
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from .config import settings
from .metrics import metrics

log = logging.getLogger("scorer")


class ScorerUnavailable(Exception):
    pass


class Scorer:
    def __init__(self):
        self.session = None
        self.tok = None
        self.load_error = ""
        self.enabled = settings.scorer_enabled
        self.extra_delay_ms = settings.scorer_extra_delay_ms
        self.queue: asyncio.Queue | None = None
        self.workers: list[asyncio.Task] = []
        self.fail_streak = 0
        self.open_until = 0.0

    # ---------- loading ----------
    def _download(self, target: Path):
        target.mkdir(parents=True, exist_ok=True)
        base = settings.model_url.rstrip("/")
        for name in ("scorer_int8.onnx", "tokenizer.json"):
            if not (target / name).is_file():
                log.info("downloading %s/%s", base, name)
                urllib.request.urlretrieve(f"{base}/{name}", target / name)

    def load(self):
        try:
            model_dir = Path(settings.model_dir)
            if settings.model_url and not (model_dir / "scorer_int8.onnx").is_file():
                model_dir = Path("/tmp/model")
                self._download(model_dir)
            import onnxruntime as ort
            from tokenizers import Tokenizer
            opts = ort.SessionOptions()
            threads = settings.ort_threads or max(1, (os.cpu_count() or 2) // max(1, settings.scorer_workers))
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            if settings.lean_memory:
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
            self.session = ort.InferenceSession(str(model_dir / "scorer_int8.onnx"), opts,
                                                providers=["CPUExecutionProvider"])
            self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
            self.tok.no_padding()
            self.tok.enable_truncation(max_length=settings.max_len, strategy="longest_first")
            self.load_error = ""
            log.info("scorer loaded from %s (%d threads per call)", model_dir, threads)
        except Exception as e:                       # the service still starts and answers with the fallback
            self.session, self.load_error = None, repr(e)[:300]
            log.error("scorer NOT loaded: %s", self.load_error)

    @property
    def ready(self) -> bool:
        return self.session is not None and self.enabled

    def state(self) -> str:
        if self.session is None:
            return "not loaded"
        if not self.enabled:
            return "switched off"
        if time.monotonic() < self.open_until:
            return "circuit open"
        return "ok"

    # ---------- inference ----------
    def _run(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        encs = self.tok.encode_batch(pairs)
        n = max(len(e.ids) for e in encs)
        ids = np.zeros((len(encs), n), dtype=np.int64)
        mask = np.zeros((len(encs), n), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, :len(e.ids)] = e.ids
            mask[i, :len(e.ids)] = 1
        if self.extra_delay_ms:
            time.sleep(self.extra_delay_ms / 1000)
        return self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0].reshape(-1)

    async def start(self):
        self.queue = asyncio.Queue()
        self.workers = [asyncio.create_task(self._worker()) for _ in range(max(1, settings.scorer_workers))]

    async def stop(self):
        for w in self.workers:
            w.cancel()

    async def _worker(self):
        loop = asyncio.get_running_loop()
        while True:
            first = await self.queue.get()
            items, n_pairs = [first], len(first[0])
            deadline = loop.time() + settings.batch_wait_ms / 1000
            while n_pairs < settings.batch_max_pairs:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self.queue.get(), timeout)
                except asyncio.TimeoutError:
                    break
                items.append(nxt)
                n_pairs += len(nxt[0])
            items = [it for it in items if not it[1].done()]          # requests that already timed out
            if not items:
                continue
            pairs = [p for it in items for p in it[0]]
            t0 = time.perf_counter()
            try:
                scores = await loop.run_in_executor(None, self._run, pairs)
                metrics.observe("scorer_batch_seconds", time.perf_counter() - t0)
                metrics.inc("scorer_batches_total")
                metrics.inc("scorer_pairs_total", len(pairs))
                k = 0
                for pairs_i, fut in items:
                    if not fut.done():
                        fut.set_result(scores[k:k + len(pairs_i)].tolist())
                    k += len(pairs_i)
            except Exception as e:
                for _, fut in items:
                    if not fut.done():
                        fut.set_exception(e)

    async def score(self, source_marked: str, candidates: list[str]) -> list[float]:
        """Scores for (source with [[ ]] marks, candidate) pairs. Raises ScorerUnavailable -> caller falls back."""
        if self.session is None:
            raise ScorerUnavailable("model not loaded")
        if not self.enabled:
            raise ScorerUnavailable("model switched off")
        if time.monotonic() < self.open_until:
            raise ScorerUnavailable("circuit open after repeated failures")
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put(([(source_marked, c) for c in candidates], fut))
        try:
            out = await asyncio.wait_for(fut, settings.scorer_timeout_ms / 1000)
            self.fail_streak = 0
            return out
        except asyncio.TimeoutError:
            self._failed()
            raise ScorerUnavailable(f"model slower than {settings.scorer_timeout_ms} ms")
        except Exception as e:
            self._failed()
            raise ScorerUnavailable(f"model error: {e!r}"[:200])

    def _failed(self):
        self.fail_streak += 1
        if self.fail_streak >= settings.breaker_failures:
            self.open_until = time.monotonic() + settings.breaker_cooldown_s
            self.fail_streak = 0
            metrics.inc("scorer_circuit_opened_total")
            log.warning("circuit opened for %.0f s", settings.breaker_cooldown_s)


scorer = Scorer()
