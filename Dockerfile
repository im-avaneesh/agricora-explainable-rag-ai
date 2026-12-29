FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 HF_HOME=/app/.cache/huggingface
WORKDIR /app

COPY requirements.txt .
# The CPU build is much smaller. It is a separate step so a failed download does not repeat the rest.
RUN pip install --no-cache-dir torch==2.8.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt gunicorn==23.0.0

COPY . .
RUN useradd --create-home app \
 && mkdir -p data static/uploads static/heatmaps .cache \
 && chown -R app data static/uploads static/heatmaps .cache
USER app

EXPOSE 5001
# One worker, because each worker loads its own copy of the models.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "180", "--bind", "0.0.0.0:5001", "app:create_app()"]
