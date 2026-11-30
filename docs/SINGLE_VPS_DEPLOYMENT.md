# Single-VPS Docker deployment

This deployment template runs the API, ingestion worker, PostgreSQL, RabbitMQ,
Valkey, Qdrant, LiteLLM, and Celery Beat on one Linux server.

## Prepare the server

Install Docker Engine and the Docker Compose plugin. Create a production env
file from the example and replace every example value:

```sh
cp .env.production.example .env.production
```

Generate independent secrets for `DB_PASSWORD`, `RABBITMQ_PASSWORD`,
`JWT_SECRET_KEY`, `JWT_REFRESH_SECRET_KEY`, and `LITELLM_PROXY_KEY`. For values
embedded in the RabbitMQ URL, use hexadecimal characters so URL-reserved
characters cannot break the connection string. Set the actual frontend/API
domains and provider API key.

The `.env.production` file is ignored by Git. Do not commit it or put secrets in
the Compose file.

## Start the stack

Run these commands from the `backend` directory:

```sh
docker compose \
  --env-file .env.production \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.production.yml \
  config --quiet

docker compose \
  --env-file .env.production \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.production.yml \
  up -d --build
```

The one-shot `migrate` service runs Alembic before the API and worker start.
Inspect status and logs with:

```sh
docker compose --env-file .env.production \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.production.yml ps

docker compose --env-file .env.production \
  -f docker/docker-compose.yml \
  -f docker/docker-compose.production.yml logs -f api worker
```

The API is bound to `127.0.0.1` on the host. Put a TLS reverse proxy in front
of it; the database, broker, vector store, and model proxy are not published to
host ports.

## Persistent data and backups

Compose named volumes persist PostgreSQL, Qdrant, RabbitMQ, Valkey, and the
parser cache across container recreation. The API and ingestion worker share
`parse_cache_data`, mounted at `/var/lib/ragflash/parse-cache`. The parser cache
is derived data and can be rebuilt; it does not need to be included in backups.

Back up PostgreSQL to storage outside this VPS because the current upload path
stores compressed source documents in PostgreSQL. Keep backups encrypted and
test restoring them. Qdrant can be rebuilt from database chunks and embeddings,
but snapshot it as well if re-embedding cost or recovery time matters.

The production Compose file initializes a new PostgreSQL volume. It does not
migrate or copy data from an existing database; plan that separately before
pointing users at this deployment.

Do not run `docker compose down -v` on production unless you intend to delete
the database, vector-store, broker, and parser-cache volumes.

## Operational notes

- The Compose file uses named Docker volumes, which are local to this VPS. They
  do not provide cross-host storage or off-server backups.
- Verify available disk space and configure monitoring/cleanup for the cache.
- The base Compose file currently uses the Qdrant `latest` tag. Before a
  production launch, pin Qdrant to a tested version and upgrade it deliberately.
- Protect the server with a firewall and keep Docker, Linux, and container
  images updated.
