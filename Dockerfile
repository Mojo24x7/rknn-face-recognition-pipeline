FROM python:3.11-slim

WORKDIR /app

# Only runtime libs, no build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only code, NOT models
COPY app_rknn_pipeline.py pipeline_core.py auraface_embedder.py yoloface_detector.py ./

ENV PYTHONUNBUFFERED=1
ENV FLASK_ENV=production

EXPOSE 8091

CMD ["python", "app_rknn_pipeline.py"]
