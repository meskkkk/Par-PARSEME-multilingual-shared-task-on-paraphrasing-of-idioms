# PlainIdiom API: Model 3's filter + scorer (int8 ONNX, CPU) behind FastAPI.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/model STORE_PATH=/app/data/answers.json.gz
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
# model/ must contain scorer_int8.onnx and tokenizer.json (from the Kaggle notebook m3-bonus-export-scorer).
# If it is empty, set MODEL_URL to a folder URL that serves both files and they are downloaded at start.
COPY model ./model

# non-root user (security)
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.getenv('PORT', '8000'))"
# One process per container: the async server + micro-batching uses all cores; scale out with more replicas.
# PORT is set by the platform (Railway, Render, ...); 8000 otherwise.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-keep-alive 30"]
