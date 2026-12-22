FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY demo/requirements.txt .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0 \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY configs/datasets.json configs/yolo26n.yaml configs/
COPY pillbox4/dataset.py pillbox4/predictor.py pillbox4/checkpoint.py pillbox4/official.py pillbox4/
COPY pillbox4/common/detection.py pillbox4/common/
COPY pillbox4/yolo26/inference.py pillbox4/yolo26/checkpoint.py pillbox4/yolo26/
COPY pillbox4/yolo26/models/ pillbox4/yolo26/models/
COPY demo/app.py demo/inference.py demo/prepare_references.py demo/
COPY demo/static/ demo/static/
RUN groupadd --gid 10001 pillbox4 && useradd --uid 10001 --gid 10001 --no-create-home pillbox4
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8080/healthz', timeout=2).close()"]
CMD ["uvicorn", "demo.app:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "30", "--no-access-log"]
