# Production image for the Fake News Detection web app (Streamlit).
# Works on Hugging Face Spaces (Docker SDK) and any container host that sets $PORT.
#   docker build -t fake-news-app .
#   docker run -p 7860:7860 fake-news-app      ->  http://localhost:7860
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

# Run as a normal user (required by Hugging Face Spaces, good practice everywhere)
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# Install the pinned dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# App code, saved model pipelines and result tables (dataset excluded via .dockerignore)
COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 7860

# Streamlit's built-in health endpoint answers "ok" once the server is up
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '7860'), timeout=4)"

CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
