FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VIRTUALENVS_CREATE=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libmagic1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir poetry==2.1.3

COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction --no-ansi

RUN addgroup --system --gid 10001 ragflash \
    && adduser --system --uid 10001 --ingroup ragflash --home /home/ragflash ragflash \
    && mkdir -p /var/lib/ragflash/parse-cache \
    && chown -R ragflash:ragflash /app /var/lib/ragflash /home/ragflash

COPY --chown=ragflash:ragflash app ./app
COPY --chown=ragflash:ragflash migrations ./migrations
COPY --chown=ragflash:ragflash main.py app_environment.py alembic.ini ./

USER ragflash

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
