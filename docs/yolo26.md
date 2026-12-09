# YOLO26 Experiments

YOLO26n / s / m / x 중 하나를 골라 학습과 검증을 진행하고 공식 테스트 이미지 842장의 예측을 Kaggle에 제출합니다. 명령은 Siyooni 서버의 저장소 루트에서 실행합니다. LUDO가 GPU 작업을 실행하고 학습 결과와 제출 파일은 Siyooni 서버의 모델별 실행 폴더에 저장합니다.

## Setup

[설치](../README.md#installation)와 [공식 데이터 다운로드](../README.md#data-preparation)를 마치고 LUDO 작업 예약이 가능한 터미널에서 아래 명령을 실행합니다. `DATA_ROOT`를 공식 데이터를 내려받은 경로로 맞추고 `MODEL`에는 이번에 실행할 모델 하나를 지정합니다. 모델을 바꾸거나 새 실험을 시작할 때는 새 `RUN_DIR`을 만들고 해당 모델의 가중치가 이미 있으면 다운로드를 건너뜁니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
MODEL=yolo26m
RUN_DIR="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-$MODEL"
IMAGE=pillbox4-yolo26:torch210-cu128-5e726e9-r1

git submodule update --init models/yolo26/ultralytics
mkdir -p "$DATA_ROOT/weights"
curl -fL "https://github.com/ultralytics/assets/releases/download/v8.4.0/${MODEL}.pt" \
  -o "$DATA_ROOT/weights/${MODEL}.pt"
```

`$DATA_ROOT/yolo/`를 처음 만들 때만 아래 데이터 변환을 실행합니다. 공식 학습 이미지 232장 중 라벨 오류가 확인된 12장을 제외하고 같은 약제 조합을 한쪽에 묶어 학습 176장 / 검증 44장으로 나눕니다. 준비된 데이터는 모델마다 재사용할 수 있습니다.

```bash
python models/yolo26/scripts/prepare.py --data-root "$DATA_ROOT" --output "$DATA_ROOT/yolo"
```

같은 태그의 이미지가 LUDO에 준비돼 있으면 재사용합니다. 처음 준비할 때는 다음 명령으로 빌드합니다.

```bash
docker -H ssh://ludo-lab-sykim build -t "$IMAGE" models/yolo26
```

## Training

아래 표는 기본 설정(입력 640×640 / 배치 4)으로 실행했을 때 사용한 **GPU 예약량 예시**입니다. 새 설정의 메모리 사용량을 먼저 확인하려면 `train`을 `smoke`로 바꿔 1 epoch 테스트를 예약할 수 있습니다.

| 모델 | 시험 실행 (MiB) | 학습 (MiB) | 추론 (MiB) |
| --- | ---: | ---: | ---: |
| YOLO26n / YOLO26s | 5120 | 4096 | 4096 |
| YOLO26m | 8192 | 5120 | 4096 |
| YOLO26x | 16384 | 8704 | 4608 |

아래는 YOLO26m 예시입니다. 다른 모델을 선택했다면 표의 학습과 추론 예약량을 적용합니다. `sbatch`가 출력한 작업 ID는 `sacct -j`로 상태를 확인하거나 `gpu-logs`로 로그를 보는 데 사용할 수 있습니다.

```bash
TRAIN_GPU_MIB=5120
python models/yolo26/scripts/stage_job.py train --model "$MODEL" \
  --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" --image "$IMAGE" --gpu-memory-mib "$TRAIN_GPU_MIB"
sbatch "$RUN_DIR/train/job.yaml"
```

학습과 검증이 끝나면 `12345`를 출력된 학습 작업 ID로 바꿔 결과를 가져옵니다. 검증 mAP@0.75:0.95로 선택한 가중치 `selected.pt`와 평가 기록이 `train/result`에 저장됩니다.

```bash
TRAIN_JOB_ID=12345
gpu-fetch "$TRAIN_JOB_ID" --dest "$RUN_DIR/train/result"
```

## Test Inference

학습과 같은 `MODEL`과 `RUN_DIR`을 사용합니다. 추론이 끝나면 `12346`을 출력된 추론 작업 ID로 바꿔 모델별 제출 CSV를 가져옵니다.

```bash
INFER_GPU_MIB=4096
python models/yolo26/scripts/stage_job.py infer --model "$MODEL" \
  --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" --image "$IMAGE" --gpu-memory-mib "$INFER_GPU_MIB"
sbatch "$RUN_DIR/infer/job.yaml"
```

```bash
INFER_JOB_ID=12346
gpu-fetch "$INFER_JOB_ID" --dest "$RUN_DIR/infer/result"
```

## Kaggle Submission

[Kaggle 인증](setup.md#kaggle-authentication)을 마치고 [Team 탭](https://www.kaggle.com/competitions/ai-16-object-detection/team)에서 본인 계정이 **PillBox4** 소속인지 확인합니다. 첫 명령은 CSV가 공식 테스트 이미지 전체를 포함하는지 검증합니다. 실제로 제출할 때는 `YOUR_KAGGLE_USERNAME`을 본인 사용자명으로 바꾸고 두 번째 명령을 실행합니다.

```bash
CSV="$RUN_DIR/infer/result/pillbox4_${MODEL}_submission.csv"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" --csv "$CSV"

with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --csv "$CSV" --purpose "${MODEL} - test inference" --expected-account YOUR_KAGGLE_USERNAME \
  --submit --wait-seconds 180
```

채점이 지연되거나 업로드 응답이 끊겼다면 같은 CSV와 실행 폴더로 제출 상태를 조회합니다. 제출 ID와 공개 점수는 `submission_status.json`에 기록됩니다.

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --csv "$CSV" --status
```

## VS Code Colab

[VS Code에서 Colab GPU 런타임을 연결](setup.md#vs-code-colab)한 뒤 Colab 터미널의 저장소 루트로 이동합니다. Ultralytics 서브모듈을 포함한 소스와 초기 가중치 및 준비된 `yolo/` 폴더를 런타임에 둡니다. `DATA_ROOT`를 업로드한 데이터 경로로 바꾸고 Colab이 제공하는 PyTorch와 CUDA로 학습합니다.

```bash
DATA_ROOT=/content/pillbox4-data
MODEL=yolo26m
RUN_DIR="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-$MODEL"
python -m pip install -r models/yolo26/requirements.txt
python -m pip install --no-deps models/yolo26/ultralytics
python models/yolo26/scripts/run.py train --model "$MODEL" --data "$DATA_ROOT/yolo" \
  --weights "$DATA_ROOT/weights/${MODEL}.pt" --output "$RUN_DIR/train/result"
```
