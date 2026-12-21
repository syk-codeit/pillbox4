# Setup Guide

저장소를 내려받는 방법과 macOS / Linux의 가상 환경 설정은 README의 [Installation](../README.md#installation)에서 확인할 수 있습니다. Windows에서 가상 환경을 설정할 때는 [venv on Windows](#venv-on-windows)를 따릅니다.

## Kaggle Authentication

가상 환경을 활성화하고 의존성을 설치한 터미널에서 아래 명령을 실행하면 [Kaggle API 설정](https://www.kaggle.com/settings/api)에서 발급한 토큰을 프로젝트 전용 파일에 저장해 재사용할 수 있습니다. 계정이 여러 개라면 `PILLBOX4_KAGGLE_DIR`에 `$HOME/.config/pillbox4/accounts/my-team-account`처럼 계정별 경로를 지정해 토큰과 CLI 설정을 분리합니다.

```bash
PILLBOX4_KAGGLE_DIR="$HOME/.config/pillbox4"
if [ ! -s "$PILLBOX4_KAGGLE_DIR/kaggle-token" ]; then
  (
    umask 077
    mkdir -p "$PILLBOX4_KAGGLE_DIR"
    printf 'Kaggle API token: ' >&2
    read -r -s pillbox4_token || exit 1
    printf '\n' >&2
    test -n "$pillbox4_token" && printf '%s\n' "$pillbox4_token" > "$PILLBOX4_KAGGLE_DIR/kaggle-token"
  )
fi

with_kaggle() (
  if [ ! -s "$PILLBOX4_KAGGLE_DIR/kaggle-token" ]; then
    printf '%s\n' "Kaggle token file is missing: $PILLBOX4_KAGGLE_DIR/kaggle-token" >&2
    exit 1
  fi
  unset KAGGLE_USERNAME KAGGLE_KEY
  KAGGLE_ENABLE_OAUTH=0 KAGGLE_CONFIG_DIR="$PILLBOX4_KAGGLE_DIR" \
    KAGGLE_API_TOKEN="$PILLBOX4_KAGGLE_DIR/kaggle-token" "$@"
)
with_kaggle python -m kaggle.cli competitions files ai-16-object-detection --page-size 5
```

파일 목록이 표시되면 같은 터미널에서 [Getting Started](../README.md#getting-started)의 데이터 준비 명령을 이어서 실행합니다. 새 터미널에서는 `with_kaggle`을 다시 정의합니다.

## venv on Windows

Git Bash에서 Python **3.13.18**을 확인한 뒤 가상 환경을 만들고 의존성을 설치합니다. 설치가 끝나면 같은 터미널에서 [Kaggle Authentication](#kaggle-authentication)과 README의 [Getting Started](../README.md#getting-started)를 이어서 실행합니다.

```bash
py -3.13 --version
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

PowerShell에서 기존 가상 환경을 활성화할 때는 `.\.venv\Scripts\Activate.ps1`을 실행합니다. 가이드의 Kaggle 인증과 데이터 준비 예시는 Git Bash 기준입니다.

## Docker

[Getting Started](../README.md#getting-started)의 `prepare_dataset.py`를 실행해 `DATA_ROOT/kaggle/`에 공식 ZIP과 압축 해제본을 준비하고 `DATA_ROOT/datasets/test/images/`에 공식 테스트 사진을 준비합니다. 아래 `DATA_ROOT`를 데이터 준비 단계에서 사용한 경로로 맞추면 컨테이너는 데이터를 읽기 전용으로 연결하고 결과를 별도 실행 폴더에 저장합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
REVISION=$(git rev-parse HEAD)
DOCKER_RUN="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-dummy-docker"

docker build --target cpu -t pillbox4:cpu .
mkdir -p "$DOCKER_RUN"
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$DATA_ROOT:/data:ro" -v "$DOCKER_RUN:/run-output" pillbox4:cpu sh -ec '
    python scripts/inspect_dataset.py --data-root /data --run-dir /run-output --source-revision "$1"
    python scripts/generate_dummy_submission.py --data-root /data --run-dir /run-output
    python scripts/submit_to_kaggle.py --data-root /data --run-dir /run-output
  ' sh "$REVISION"
```

## GPU Training

NVIDIA 드라이버가 설치된 환경에서 `nvidia-smi`로 GPU를 확인합니다. 기준 환경은 PyTorch 2.10.0 / CUDA 12.8 / Ultralytics 8.4.230입니다. 검수된 데이터와 [사전 학습 가중치](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)를 [데이터 폴더 구조](../README.md#데이터-폴더-구조)에 맞게 배치합니다.

### Python

프로젝트 루트에서 가상 환경을 활성화합니다. 공통 패키지는 `requirements.txt`에 모았습니다. GPU 환경에서는 CUDA에 맞는 PyTorch를 설치한 뒤 Ultralytics와 `ultralytics-thop`을 함께 설치합니다. 마지막 명령의 `--no-deps`는 PyTorch와 headless OpenCV를 지정한 버전으로 유지합니다.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps --no-build-isolation ultralytics-thop==2.0.18 https://github.com/ultralytics/ultralytics/archive/5e726e9c57209907d7a0d2dd91307c1863a18268.zip
python -c 'import torch, ultralytics; print(ultralytics.__version__, torch.cuda.get_device_name())'
python -m unittest discover -s tests
```

### GPU Docker

NVIDIA Container Toolkit을 사용할 수 있는 호스트에서 실행합니다. 입력은 읽기 전용으로 연결하고 `runs/`만 쓰기 가능하게 연결합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
mkdir -p "$DATA_ROOT/runs"
docker build --target gpu --build-arg REVISION="$(git rev-parse HEAD)" -t pillbox4:gpu .
docker run --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)" \
  -v "$DATA_ROOT:/data:ro" -v "$DATA_ROOT/runs:/data/runs" \
  pillbox4:gpu python train.py --data-root /data --dataset min80 --epochs 50
```

같은 이미지로 `evaluate.py`와 `predict.py`도 실행할 수 있습니다. 추론 파일을 유지하려면 `--output /data/runs/submission.csv`처럼 연결한 쓰기 가능 경로를 사용합니다.

## VS Code Colab

Microsoft Jupyter와 Google Colab(`google.colab`) 확장을 설치한 뒤 [실행 노트북](../notebooks/pillbox4_quickstart.ipynb)에서 **Select Kernel → Colab → CPU / Latest**를 선택합니다. 로컬 VS Code의 **Upload to Colab**으로 같은 커밋의 `scripts/` / `configs/` / `pillbox4/` / `requirements.txt`를 런타임의 `/content/pillbox4/`에 올립니다.

`/content/pillbox4-data/kaggle/`에 공식 ZIP이 없다면 Colab 터미널에서 토큰을 숨김 입력으로 받아 다운로드 명령에만 전달합니다.

```bash
cd /content/pillbox4
python -m pip install -r requirements.txt
(
  colab_kaggle_dir=$(mktemp -d) || exit 1
  trap 'rm -rf -- "$colab_kaggle_dir"' EXIT
  printf 'Kaggle API token: ' >&2
  read -r -s pillbox4_token || exit 1
  printf '\n' >&2
  test -n "$pillbox4_token" || exit 1
  KAGGLE_ENABLE_OAUTH=0 KAGGLE_CONFIG_DIR="$colab_kaggle_dir" KAGGLE_API_TOKEN="$pillbox4_token" \
    python scripts/prepare_dataset.py --data-root /content/pillbox4-data
)
```

노트북의 `PROJECT`와 `DATA_ROOT`에 각각 코드 업로드 경로와 데이터 경로를 넣고 `SOURCE_REVISION`에 로컬 저장소의 `git rev-parse HEAD` 결과를 넣어 실행합니다. 환경별 결과를 비교할 때는 `environment.json`의 코드 버전과 ZIP 체크섬을 대조한 뒤 클래스 집계와 임시 CSV가 일치하는지 확인합니다.

## Kaggle Submission

[Kaggle Team 탭](https://www.kaggle.com/competitions/ai-16-object-detection/team)에서 본인 계정이 **PillBox4** 소속인지 확인합니다. [Kaggle Authentication](#kaggle-authentication)을 마친 터미널에서 `DATA_ROOT`와 `RUN_DIR`을 검증한 실행에 맞게 설정한 뒤 `YOUR_KAGGLE_USERNAME`을 본인 사용자명으로 바꿉니다. 제출 메시지에는 `pillbox4`와 제출 목적 및 실행 이름이 들어가며 임시 제출도 일일 한도에 포함됩니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --expected-account YOUR_KAGGLE_USERNAME --submit --wait-seconds 180
```

채점이 지연되거나 업로드 응답이 끊기면 아래 명령으로 같은 실행의 제출 상태를 조회합니다. Kaggle에서 확인한 제출 ID와 공개 점수는 `submission_status.json`에 기록됩니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" --status
```
