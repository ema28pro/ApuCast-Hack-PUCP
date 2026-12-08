# Container 1 (apucast-api): Lightweight API + RAM cache (~70 MB RAM, zero torch/onnx)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY app/backend/api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app/gfs_forecast.py ./app/gfs_forecast.py
COPY app/backend/__init__.py ./app/backend/__init__.py
COPY app/backend/shared/ ./app/backend/shared/
COPY app/backend/api/ ./app/backend/api/
COPY app/backend/model/__init__.py ./app/backend/model/__init__.py
COPY app/backend/model/services/__init__.py ./app/backend/model/services/__init__.py
COPY app/backend/model/services/model_runner.py ./app/backend/model/services/model_runner.py
COPY data/ ./data/

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
