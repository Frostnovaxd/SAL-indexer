# Python 3.12 image for SAL-indexer (API + Worker)

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME="/root/.cache/huggingface"

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 1. Install CPU-only PyTorch wheel first (cached unless base image changes).
#    Override PYTORCH_INDEX_URL at build time for CUDA builds.
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url "${PYTORCH_INDEX_URL}" torch

# 2. Install build backend + third-party dependencies from pyproject.toml ONLY.
#    Cached across all application code and doc edits.
COPY pyproject.toml ./
RUN python -c "import tomllib, subprocess; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call(['pip', 'install', 'hatchling', *deps])"

# 3. Lightweight app layers (~50KB total, ~2s rebuild & export on code changes).
COPY sql ./sql
COPY rubrics ./rubrics
COPY README.md ./
COPY src ./src
RUN pip install --no-deps --no-build-isolation .

EXPOSE 8000

CMD ["sal-indexer-api"]
