# syntax=docker/dockerfile:1

# Twitter-RoBERTa (CC BY 4.0), pinned to one revision and checked by checksum.
FROM scratch AS model
ARG MODEL_URL=https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/resolve/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
ADD --chmod=644 --checksum=sha256:d2fba19997da698157196ba16f5fcb30a97a7551cef6845a0f3d743ee19c6129 \
    ${MODEL_URL}/config.json /model/config.json
ADD --chmod=644 --checksum=sha256:1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5 \
    ${MODEL_URL}/merges.txt /model/merges.txt
ADD --chmod=644 --checksum=sha256:06b4d46c8e752d410213d9548eb27a54db70fda0319b6271fb8d59dead5e1cab \
    ${MODEL_URL}/vocab.json /model/vocab.json
ADD --chmod=644 --checksum=sha256:378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d \
    ${MODEL_URL}/special_tokens_map.json /model/special_tokens_map.json
ADD --chmod=644 --checksum=sha256:4d24a3e32a88ed1c4e5b789fc6644e2e767500554e954b27dccf52a8e762cbae \
    ${MODEL_URL}/pytorch_model.bin /model/pytorch_model.bin

FROM python:3.13-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 1001 --create-home app
WORKDIR /app

FROM base AS api
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=docker/requirements-api.txt,target=/tmp/requirements.txt \
    pip install -r /tmp/requirements.txt
COPY --link --from=model /model models/pretrained/twitter-roberta
# Holds the baseline too, if it has been trained on this computer.
COPY models/comparison_test.json models/
COPY models/v1 models/v1
COPY configs configs
COPY src/sentiment src/sentiment
COPY app/__init__.py app/api.py app/
ENV PYTHONPATH=/app/src HF_HUB_OFFLINE=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --start-interval=2s \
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
