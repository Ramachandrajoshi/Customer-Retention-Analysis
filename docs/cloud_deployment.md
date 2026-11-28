# Cloud-Native Design and Packaging

## What gets deployed

| Need | In this project | In the cloud |
|---|---|---|
| Application services | Streamlit UI (port 8501) and FastAPI API (port 8000), both from one Docker image | Two container services (e.g. Azure Container Apps, AWS ECS/Fargate, Google Cloud Run) |
| Model artefact | `models/churn_model.joblib` (pipeline, version, thresholds, reference customer) | Versioned file in object storage (S3 / Blob / GCS) or a model registry, loaded at start-up |
| Configuration | Environment variables read by `src/churn/config.py` (`.env.example`) | Platform environment settings per environment (dev / test / prod) |
| Persistent data | SQLite file on a Docker volume (`/app/var`) | Managed PostgreSQL. Only `db.py` would change |

## Containerisation
- `Dockerfile`: slim Python base, dependencies installed in a cached layer, runs as a non-root user, health check on Streamlit's `/_stcore/health`.
- `docker-compose.yml`: runs the UI and API from the same image, sharing a named volume for the database.

```
docker compose up --build
# UI  -> http://localhost:8501
# API -> http://localhost:8000/docs
```

## Scalability
- The API is stateless (the model is read-only and state lives in the database), so you add replicas behind a load balancer when traffic grows (`--workers` per container plus horizontal scaling).
- Scoring all 2,200 customers takes about 26 ms. Larger customer bases would be scored in a scheduled batch job rather than on each request.
- SQLite allows only one writer at a time. Moving to PostgreSQL removes that limit for many replicas.

## Secrets
- The prototype has no secrets. In production, database passwords and API keys would come from a secret manager (Azure Key Vault / AWS Secrets Manager), injected as environment variables, never committed to Git (`.env` is in `.gitignore`).
- Add authentication (API keys or OAuth) to the API and SSO to the UI.

## Monitoring
- **Health:** `/health` on the API and `/_stcore/health` on the UI, used by container health checks and load balancers.
- **Operations:** container logs and request latency/error rates in the platform's monitoring (CloudWatch / Azure Monitor).
- **Model:** every prediction is logged with the model version. Track the weekly share of High-risk customers and the average score, compare predictions with actual churn once outcomes are known, and retrain when recall drops or input distributions drift.
