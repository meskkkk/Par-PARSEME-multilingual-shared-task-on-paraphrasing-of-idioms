"""All settings come from environment variables, so the same image runs locally and in the cloud."""
import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _list(name: str) -> list[str]:
    return [x.strip() for x in os.getenv(name, "").split(",") if x.strip()]


@dataclass
class Settings:
    # --- the model (Model 3's scorer, int8 ONNX) ---
    model_dir: str = os.getenv("MODEL_DIR", "/app/model")
    model_url: str = os.getenv("MODEL_URL", "")          # optional: download the model at start if not in the image
    scorer_enabled: bool = _bool("SCORER_ENABLED", True)  # False = model switched off (failure test)
    scorer_timeout_ms: int = int(os.getenv("SCORER_TIMEOUT_MS", "2000"))
    scorer_extra_delay_ms: int = int(os.getenv("SCORER_EXTRA_DELAY_MS", "0"))  # simulate a slow model
    max_len: int = int(os.getenv("MAX_LEN", "256"))
    batch_max_pairs: int = int(os.getenv("BATCH_MAX_PAIRS", "64"))
    batch_wait_ms: float = float(os.getenv("BATCH_WAIT_MS", "4"))
    scorer_workers: int = int(os.getenv("SCORER_WORKERS", "2"))
    ort_threads: int = int(os.getenv("ORT_THREADS", "0"))   # 0 = number of CPUs / workers
    lean_memory: bool = _bool("LEAN_MEMORY", False)          # no onnxruntime memory arena: fits 512 MB-1 GB free plans
    breaker_failures: int = int(os.getenv("BREAKER_FAILURES", "5"))
    breaker_cooldown_s: float = float(os.getenv("BREAKER_COOLDOWN_S", "30"))

    # --- the generator (writes the candidates; any OpenAI-compatible API) ---
    generator: str = os.getenv("GENERATOR", "none")       # "openai" or "none"
    gen_base_url: str = os.getenv("GEN_BASE_URL", "")
    gen_api_key: str = os.getenv("GEN_API_KEY", "")
    gen_model: str = os.getenv("GEN_MODEL", "")
    gen_candidates: int = int(os.getenv("GEN_CANDIDATES", "4"))
    gen_timeout_s: float = float(os.getenv("GEN_TIMEOUT_S", "20"))
    gen_examples: int = int(os.getenv("GEN_EXAMPLES", "3"))
    gen_max_tokens: int = int(os.getenv("GEN_MAX_TOKENS", "1024"))
    gen_reasoning_effort: str = os.getenv("GEN_REASONING_EFFORT", "")

    # --- data, cache, queue ---
    store_path: str = os.getenv("STORE_PATH", "/app/data/answers.json.gz")
    cache_size: int = int(os.getenv("CACHE_SIZE", "5000"))
    job_workers: int = int(os.getenv("JOB_WORKERS", "2"))
    job_max_items: int = int(os.getenv("JOB_MAX_ITEMS", "200"))

    # --- security and limits ---
    api_keys: list[str] = field(default_factory=lambda: _list("API_KEYS"))   # empty = open (local tests only)
    admin_key: str = os.getenv("ADMIN_KEY", "")
    rate_per_key: float = float(os.getenv("RATE_PER_KEY", "0"))               # requests/second per key, 0 = off
    max_candidates: int = int(os.getenv("MAX_CANDIDATES", "34"))
    max_chars: int = int(os.getenv("MAX_CHARS", "1000"))


settings = Settings()
