FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KUIH_TTS_CACHE=/data/cache

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY docker/requirements.txt ./docker-requirements.txt
RUN pip install . -r docker-requirements.txt

COPY docker/app.py ./app.py
COPY docker/frontend ./frontend

RUN mkdir -p /data/cache
VOLUME ["/data/cache"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
