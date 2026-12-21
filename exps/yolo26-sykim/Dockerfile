FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca

ENV YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/pillbox4-ultralytics \
    MPLCONFIGDIR=/tmp/pillbox4-matplotlib \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN python -m pip install --no-cache-dir \
    'setuptools==80.9.0' 'wheel==0.45.1' 'numpy==2.2.6' 'matplotlib==3.10.3' 'opencv-python-headless==4.12.0.88' \
    'pillow==11.3.0' 'pyyaml==6.0.2' 'requests==2.32.5' 'scipy==1.15.3' \
    'polars==1.31.0' 'psutil==7.0.0' 'ultralytics-thop==2.0.18' 'pycocotools==2.0.10'

COPY ultralytics /opt/ultralytics
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation /opt/ultralytics
