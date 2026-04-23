FROM python:3.13-slim

# ── System deps ──────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git libxml2-dev libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

# ── Poetry ───────────────────────────────────────────────────────────────────
ENV POETRY_VERSION=1.8.3 \
    POETRY_HOME=/opt/poetry \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN curl -sSL https://install.python-poetry.org | python3 - \
    && ln -s /opt/poetry/bin/poetry /usr/local/bin/poetry

WORKDIR /app

# ── Install dependencies (layer-cached) ─────────────────────────────────────
COPY pyproject.toml poetry.lock* ./
RUN poetry install --without dev --no-root

# ── Install package ──────────────────────────────────────────────────────────
COPY . .
RUN poetry install --without dev

# ── Directories ──────────────────────────────────────────────────────────────
RUN mkdir -p /app/data /app/results /app/.edgar_cache /app/configs

# ── Non-root user ────────────────────────────────────────────────────────────
RUN useradd -m -u 1001 edgar && chown -R edgar:edgar /app
USER edgar

EXPOSE 8888

ENTRYPOINT ["poetry", "run"]
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--NotebookApp.token=''"]
