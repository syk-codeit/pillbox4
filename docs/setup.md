# Setup Guide

[프로젝트 설치](../README.md#installation)를 마친 뒤 프로젝트 루트에서 실행합니다. 아래 Bash 예시는 기본 데이터 경로 `$HOME/data/pillbox4`를 사용합니다.

| 목적 | 준비 순서 |
|---|---|
| 모델 학습 | [검수된 데이터셋](#검수된-데이터셋) → [GPU 환경](#gpu-training) → [YOLO26n](#checkpoint-conversion) 또는 [Faster R-CNN](#faster-r-cnn-weights) 초기 가중치 → [학습](../README.md#training) |
| 기존 가중치로 검증 | [PyTorch 설치](#python) → [검증 데이터](#검수된-데이터셋) → [평가](../README.md#evaluation) |
| 공식 테스트 사진 추론과 제출 | [Kaggle 인증](#kaggle-authentication) → [공식 데이터 준비](#data-preparation) → [PyTorch 설치](#python) → [학습한 가중치로 추론](../README.md#inference) → [CSV 검사와 제출](#kaggle-submission) |
| 제출 형식만 확인 | [공식 데이터 준비](#data-preparation) → [임시 CSV 생성](#generate-a-dummy-submission-csv) |

[Windows](#venv-on-windows) / [Docker](#docker) / [GPU Docker](#gpu-docker) / [VS Code Colab](#vs-code-colab) / [원격 GPU 실행](../tools/gpu_jobs/README.md)

## venv on Windows

Git Bash에서 Python **3.13.18**을 확인한 뒤 가상 환경을 만들고 의존성을 설치합니다. 공식 사진을 내려받으려면 같은 터미널에서 [Kaggle 인증](#kaggle-authentication)과 [데이터 준비](#data-preparation)를 이어서 실행합니다.

```bash
py -3.13 --version
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

PowerShell에서 기존 가상 환경을 활성화할 때는 `.\.venv\Scripts\Activate.ps1`을 실행합니다. 가이드의 Kaggle 인증과 데이터 준비 예시는 Git Bash 기준입니다.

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

파일 목록이 표시되면 같은 터미널에서 [공식 데이터 준비](#data-preparation) 명령을 이어서 실행합니다. 새 터미널에서는 `with_kaggle`을 다시 정의합니다.

## Data Preparation

**1. 데이터 다운로드** — `DATA_ROOT/kaggle/`에 공식 ZIP을 내려받아 학습 사진 232장과 테스트 사진 842장을 풀고 제출용 사진 842장을 `datasets/test/images/`에 준비합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
with_kaggle python scripts/prepare_dataset.py --data-root "$DATA_ROOT"
```

여기까지 실행하면 [공식 테스트 사진 추론](../README.md#inference)에 필요한 입력이 준비됩니다. 학습용 데이터셋은 [검수된 데이터셋](#검수된-데이터셋)을 따로 배치합니다.

**2. 데이터 점검(선택)** — 실행 폴더를 만들고 COCO 라벨 점검 결과, 클래스별 집계와 바운딩 박스 예시를 저장합니다.

```bash
RUN_DIR="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-dummy-venv"

python scripts/inspect_dataset.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --source-revision "$(git rev-parse HEAD)"
```

### Generate a Dummy Submission CSV

데이터 점검 단계에서 만든 `RUN_DIR`에 임시 제출용 CSV를 생성하고 형식을 검증합니다.

```bash
python scripts/generate_dummy_submission.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

위 명령은 제출 형식만 검사합니다. 임시 CSV도 실제로 제출하면 일일 한도에서 1회 차감됩니다. 학습한 모델의 예측 결과는 [Kaggle Submission](#kaggle-submission) 절차로 제출합니다.

## 검수된 데이터셋

[데이터셋 목록](../README.md#dataset)의 폴더 이름과 [등록 정보](../configs/datasets.json)를 기준으로 `datasets/`에 검수본을 배치합니다. 예를 들어 `--dataset yolo-rev`는 아래 구조를 읽습니다.

```text
datasets/yolo-rev/
├── images/             # train/과 val/에 <사진 ID>.png
├── labels/             # train/과 val/에 <사진 ID>.txt
├── class_map.json      # 클래스 인덱스 순으로 나열한 약제 ID
├── split.json          # 학습 / 검증 배정과 파일 체크섬
└── validation.json     # COCO 형식의 검증 정답
```

[데이터 검사 코드](../pillbox4/dataset.py)는 파일 목록과 체크섬을 대조하고 학습과 검증 사이에 사진이나 약제 조합이 겹치는지 확인합니다. 보강 데이터셋을 학습할 때는 직전 단계의 `split.json`과 `validation.json`으로 기존 사진의 배정과 검증 정답이 유지됐는지도 확인합니다.

평가만 할 때는 위 메타데이터 세 파일과 `images/val/`, `labels/val/`이 필요합니다. 단일 사진 추론에는 학습한 모델의 가중치와 입력 사진만 필요합니다. [CVAT 검수](../tools/cvat/README.md)에서 만든 수정본은 학습 경로에 자동으로 반영되지 않습니다.

## GPU Training

NVIDIA 드라이버가 설치된 환경에서 `nvidia-smi`로 GPU를 확인합니다. 기준 환경은 PyTorch 2.10.0 / CUDA 12.8입니다. 검수된 데이터와 PyTorch 가중치를 [데이터 폴더 구조](../README.md#데이터-폴더-구조)에 맞게 배치합니다.

### Python

프로젝트 루트에서 가상 환경을 활성화하고 공통 패키지와 CUDA 버전에 맞는 PyTorch를 설치합니다.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())'
python -m unittest discover -s tests
```

### Checkpoint Conversion

변환된 `weights/pytorch/yolo26n.pt`가 있다면 이 단계는 생략합니다. [원본 가중치](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)는 별도의 변환 환경에서 한 번만 읽습니다. 원본 파일은 파이썬 객체를 포함하므로 출처와 체크섬을 확인한 파일만 사용하세요.

원본을 `$HOME/data/pillbox4/weights/yolo26n.pt`에 준비합니다. [변환기](../exps/yolo26-sykim/scripts/convert_weights.py)는 원본 SHA-256을 확인한 뒤 새 폴더에 가중치와 `manifest.json`을 저장합니다. 두 모델을 모두 준비할 때는 YOLO26n 변환을 먼저 실행하세요. 이미 `weights/pytorch/` 폴더가 있다면 `--output`에 새 경로를 지정하고 변환된 `yolo26n.pt`만 `weights/pytorch/`에 복사합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
CONVERT_ENV=$(mktemp -d)
python -m venv "$CONVERT_ENV"
"$CONVERT_ENV/bin/python" -m pip install torch==2.10.0 torchvision==0.25.0 ultralytics==8.4.230
PYTHONPATH=. "$CONVERT_ENV/bin/python" exps/yolo26-sykim/scripts/convert_weights.py \
  --weights "$DATA_ROOT/weights/yolo26n.pt" --output "$DATA_ROOT/weights/pytorch"
```

80개 COCO 클래스용 초기 가중치는 학습에 사용하며 약제 추론에는 학습 후 생성한 `best.pt`를 사용합니다.

기존 학습 결과도 함께 변환하려면 같은 명령에 `--runs`로 검증된 실행 폴더들의 상위 경로를 전달합니다. 각 실행 폴더에는 신뢰할 수 있는 `verified.json`과 `input/class_map.json` 및 `result/e50/` 또는 `result/e100/`의 `best.pt` / `final.pt`가 필요합니다. 변환기는 원본 해시와 클래스 순서를 확인하고 두 검출 헤드의 출력을 대조한 후 새 폴더에 저장합니다. 기존 출력 폴더는 덮어쓰지 않습니다.

### Faster R-CNN Weights

torchvision의 ResNet-50 FPN v2 COCO_V1 가중치를 한 번 내려받습니다. [Faster R-CNN 설정](../configs/fasterrcnn.yaml)에 지정된 SHA-256을 학습 전에 검사합니다. 원격 작업도 이 파일을 입력에 포함하므로 GPU 서버에서 다시 내려받을 필요가 없습니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
mkdir -p "$DATA_ROOT/weights/pytorch"
FILE=fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
test -s "$DATA_ROOT/weights/pytorch/$FILE" || curl -fL "https://download.pytorch.org/models/$FILE" -o "$DATA_ROOT/weights/pytorch/$FILE"
```

준비가 끝나면 [학습 / 평가 / 추론 명령](../README.md#usage)을 사용합니다. 모델별 기본값과 결과 파일은 [모델 가이드](models.md)에 정리했습니다.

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

## Docker

CPU 컨테이너에서 공식 라벨과 임시 CSV를 검사합니다. 모델 학습은 [GPU Docker](#gpu-docker)를 참고하세요.

[공식 데이터 준비](#data-preparation)의 `prepare_dataset.py`를 실행해 `DATA_ROOT/kaggle/`에 공식 ZIP과 압축 해제본을 준비하고 `DATA_ROOT/datasets/test/images/`에 공식 테스트 사진을 준비합니다. 아래 `DATA_ROOT`를 데이터 준비 단계에서 사용한 경로로 맞추면 컨테이너는 데이터를 읽기 전용으로 연결하고 결과를 별도 실행 폴더에 저장합니다.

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

[공식 데이터 준비](#data-preparation)를 마친 뒤 [추론 명령](../README.md#inference)으로 만든 CSV를 검사합니다. 아래 세 단계는 같은 터미널에서 실행합니다. 원격 실행이라면 `CSV`를 내려받은 예측 파일 경로로 바꿉니다.

| 모델과 데이터셋 | `RUN` | `CSV` | `--purpose` |
|---|---|---|---|
| YOLO26n / min80 | `$DATA_ROOT/runs/min80-e50` | `$PWD/submission.csv` | `YOLO26n / min80 / 50 epochs / Best` |
| Faster R-CNN / yolo-rev | `$DATA_ROOT/runs/fasterrcnn-yolo-rev-e50` | `$PWD/fasterrcnn.csv` | `Faster R-CNN / yolo-rev / 50 epochs / Best` |

**1. 모델 예측 CSV 검사** — 아래는 YOLO26n의 예시입니다. Faster R-CNN을 제출할 때는 표에 맞게 `RUN`과 `CSV`를 바꾸고 제출 단계의 `--purpose`도 변경합니다. 검사만으로는 제출되지 않습니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
RUN="$DATA_ROOT/runs/min80-e50"
CSV="$PWD/submission.csv"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --class-map "$RUN/class_map.json" --csv "$CSV"
```

**2. Kaggle 제출** — [Kaggle 인증](#kaggle-authentication)을 마치고 [Team 탭](https://www.kaggle.com/competitions/ai-16-object-detection/team)에서 본인 계정이 **PillBox4** 소속인지 확인합니다. `YOUR_KAGGLE_USERNAME`을 본인 사용자명으로 바꾼 뒤 한 번만 실행합니다. `--csv`를 생략하면 스크립트가 임시 CSV를 찾습니다. **실제 제출은 일일 한도에서 1회를 사용합니다.**

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --class-map "$RUN/class_map.json" --csv "$CSV" \
  --expected-account YOUR_KAGGLE_USERNAME --purpose "YOLO26n / min80 / 50 epochs / Best" \
  --submit --wait-seconds 180
```

**3. 채점 상태 조회** — 채점이 늦어지거나 업로드 응답이 끊기면 `--status`로 기존 제출을 조회합니다. 제출 ID와 공개 점수는 `$RUN/submission_status.json`에 기록됩니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --class-map "$RUN/class_map.json" --csv "$CSV" --status
```

### 임시 CSV 제출

형식 점검만 한다면 [임시 CSV 생성과 검사](#generate-a-dummy-submission-csv)에서 마칩니다. 실제 채점을 확인해야 할 때만 해당 단계의 `RUN_DIR`과 인증된 팀 계정을 사용합니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --expected-account YOUR_KAGGLE_USERNAME --submit --wait-seconds 180
```

채점이 지연되거나 업로드 응답이 끊기면 아래 명령으로 같은 실행의 제출 상태를 조회합니다. Kaggle에서 확인한 제출 ID와 공개 점수는 `submission_status.json`에 기록됩니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" --status
```
