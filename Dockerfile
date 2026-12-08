FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    ASSISTANT_DATA_DIR=/app/data

WORKDIR /app

RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.29" \
    "python-multipart>=0.0.9" \
    "httpx>=0.27" \
    "numpy>=1.25" \
    "fastembed>=0.3" \
    "pypdf>=4.0" \
    "python-dotenv>=1.0" \
    "scrapy>=2.11"

COPY assistant ./assistant
COPY web ./web
COPY samples ./samples

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["python", "-m", "assistant"]
