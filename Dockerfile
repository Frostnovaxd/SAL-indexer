# Multi-stage Python 3.12 image for SAL-indexer (API + Worker)

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install CPU-only PyTorch wheel first (cached unless base image changes).
# Override PYTORCH_INDEX_URL at build time for CUDA builds.
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url "${PYTORCH_INDEX_URL}" torch

# Install build backend + third-party dependencies from pyproject.toml in their own cached layer
# so edits to src/ or README.md never trigger re-downloading Python packages.
COPY pyproject.toml ./
RUN python -c "import tomllib, subprocess; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call(['pip', 'install', 'hatchling', *deps])"

# Copy application source and install the package itself without re-fetching dependencies.
COPY README.md ./
COPY src ./src
RUN pip install --no-deps --no-build-isolation .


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
