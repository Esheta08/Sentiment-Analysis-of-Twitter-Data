# syntax=docker/dockerfile:1

FROM python:3.13-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 1001 --create-home app
WORKDIR /app

FROM base AS api
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=docker/requirements-api.txt,target=/tmp/requirements.txt \
    pip install -r /tmp/requirements.txt
COPY models/v2 models/v2
COPY configs configs
COPY src/sentiment src/sentiment
COPY app/__init__.py app/api.py app/limit.py app/page.html app/
ENV PYTHONPATH=/app/src
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS ui
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=docker/requirements-ui.txt,target=/tmp/requirements.txt \
    pip install -r /tmp/requirements.txt
COPY app/ui.py app/
USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["python", "-m", "streamlit", "run", "app/ui.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
