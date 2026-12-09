# Container 2 (apucast-model): Dedicated ONNX Runtime inference microservice (<250 MB RAM, zero torch)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8001

WORKDIR /app

COPY app/backend/model/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app/gfs_forecast.py ./app/gfs_forecast.py
COPY app/backend/__init__.py ./app/backend/__init__.py
COPY app/backend/shared/ ./app/backend/shared/
COPY app/backend/model/ ./app/backend/model/
COPY data/ ./data/
COPY models/production/ ./models/production/

EXPOSE 8001
CMD ["sh", "-c", "uvicorn app.backend.model.main:app --host 0.0.0.0 --port ${PORT:-8001} --workers 1"]
