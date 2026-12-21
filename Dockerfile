FROM python:3.13.18-slim-bookworm AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY scripts/ scripts/
COPY pillbox4/ pillbox4/
COPY configs/ configs/
CMD ["python", "scripts/inspect_dataset.py", "--help"]

FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca AS gpu
WORKDIR /app
ENV YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/pillbox4-ultralytics \
    MPLCONFIGDIR=/tmp/pillbox4-matplotlib PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation ultralytics-thop==2.0.18 \
       https://github.com/ultralytics/ultralytics/archive/5e726e9c57209907d7a0d2dd91307c1863a18268.zip
COPY configs/ configs/
COPY pillbox4/ pillbox4/
COPY train.py evaluate.py predict.py ./
ARG REVISION=unknown
ENV PILLBOX_REVISION=$REVISION
CMD ["python", "train.py", "--help"]
