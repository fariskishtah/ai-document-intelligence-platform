# Deployment

## Local Development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
cp .env.example .env
```

Start the backend:

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Start the frontend:

```bash
cd frontend
streamlit run streamlit_app.py
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

## Docker With GraphRAG

Set `ENABLE_GRAPHRAG=true` in `.env`, then run:

```bash
docker compose --profile graph up --build
```

## Production Notes

- Replace demo auth with OAuth or managed identity.
- Move SQLite to Postgres for multi-user deployments.
- Move uploaded files to object storage.
- Use managed vector storage if local Chroma is insufficient.
- Add HTTPS, secrets management, tracing, and backups.

