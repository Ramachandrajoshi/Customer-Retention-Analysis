# One image, two entry points (UI and API) - see docker-compose.yml
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHURN_DB_PATH=/app/var/churn_platform.db

WORKDIR /app

# Install dependencies first so this layer is cached between code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code, trained model artefact, evaluation reports and seed data.
COPY src/ src/
COPY app/ app/
COPY api/ api/
COPY analysis/ analysis/
COPY models/ models/
COPY reports/ reports/
COPY data/raw/ data/raw/

# Run as a non-root user; /app/var holds the SQLite database (mount a volume here).
RUN useradd --create-home appuser && mkdir -p /app/var && chown -R appuser /app/var
USER appuser

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
