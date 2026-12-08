# Lightweight Docker image for Hugging Face Spaces (port 7860) or local Docker runs
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
WORKDIR /app

COPY app/backend/requirements-backend.txt ./requirements-backend.txt
RUN pip install --no-cache-dir -r requirements-backend.txt

COPY app/ ./app/
COPY models/ ./models/
# Optional: include data/static.npz in the build context for HF Spaces
COPY data/ ./data/

RUN mkdir -p /app/app/backend/cache && chown -R user:user /app
USER user

EXPOSE 7860

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
