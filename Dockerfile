# Multi-stage Python 3.12 image for SAL-indexer (API + Worker)

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install CPU-only PyTorch wheel first to keep image lean on CPU hosts.
# Override PYTORCH_INDEX_URL at build time for CUDA builds.
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install --index-url "${PYTORCH_INDEX_URL}" torch

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install .


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/root/.cache/huggingface"

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY sql ./sql
COPY rubrics ./rubrics
COPY src ./src

EXPOSE 8000

CMD ["sal-indexer-api"]
