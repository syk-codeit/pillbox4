# 원격 GPU 실행

`stage.py`는 프로젝트 루트의 학습 / 평가 / 추론 명령을 원격 GPU에서 실행하도록 준비합니다. GPU 서버에 동일한 라이브러리가 설치된 Docker 이미지가 필요합니다. 현재 템플릿은 `sbatch`에서 버전 1 YAML을 읽고 `gpu-fetch`로 결과를 받는 환경을 기준으로 합니다. 일반 Slurm 배치 스크립트를 사용하는 환경에서는 작업 제출 부분을 해당 도구에 맞게 변경합니다.

## 1. 준비

작업을 전송하는 PC에서는 [설치 안내](../../README.md#installation)에 따라 루트의 `requirements.txt`만 설치합니다. PyTorch와 torchvision은 GPU 서버의 실행 이미지에 포함합니다. `job.yaml`의 이미지 태그는 GPU 서버에서 사용할 수 있어야 합니다. 필요한 경우 [GPU 이미지 빌드 안내](../../docs/setup.md#gpu-docker)에 따라 GPU 호스트에 이미지를 준비한 뒤 템플릿의 `image`를 고정된 태그로 지정합니다.

| 위치 | 내용 |
|---|---|
| `$DATA_ROOT/jobs/<이름>/source/` | 실행 파일 / 패키지 / 설정 |
| `$DATA_ROOT/jobs/<이름>/input/` | 해당 명령에 필요한 사진 / 라벨 / 메타데이터 / 가중치 |
| `$DATA_ROOT/jobs/<이름>/job.yaml` | 실행 이미지 / GPU 메모리 / 명령 |
| `$DATA_ROOT/runs/<이름>/` | 가져온 결과 |

GPU에서는 코드가 `/job/src`에 있고 데이터는 `/job/input`에서 읽습니다. 결과는 `/job/output`에 저장합니다. 학습은 입력 점검을 위해 이전 단계의 분할 및 검증 메타데이터도 읽습니다. 평가와 추론에는 학습 사진이 필요하지 않습니다.

## 2. 학습

[검수된 데이터셋](../../docs/setup.md#검수된-데이터셋)과 [YOLO26n 초기 가중치](../../docs/setup.md#checkpoint-conversion)를 준비한 뒤 프로젝트 루트에서 아래 명령을 실행합니다. 처음 점검할 때는 `--dataset yolo-rev --epochs 1 --name smoke`로 준비하고 작업 이름도 `smoke`로 맞춥니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
python tools/gpu_jobs/stage.py train --dataset min80 --epochs 50 --data-root "$DATA_ROOT"
sbatch "$DATA_ROOT/jobs/min80-e50/job.yaml"
```

명령이 반환한 ID로 진행 상황을 확인합니다. 완료된 작업의 결과는 비어 있는 새 폴더에 받습니다.

```bash
sacct -j TRAIN_JOB_ID
gpu-fetch TRAIN_JOB_ID --dest "$DATA_ROOT/runs/min80-e50"
```

## 3. 평가 / 추론

다음 명령은 내려받은 Best 가중치를 사용합니다. 각각 반환된 작업 ID로 완료 여부를 확인한 뒤 결과를 받습니다.

```bash
python tools/gpu_jobs/stage.py evaluate --dataset min40 --weights runs/min80-e50/best.pt \
  --data-root "$DATA_ROOT" --name min80-on-min40
sbatch "$DATA_ROOT/jobs/min80-on-min40/job.yaml"
gpu-fetch EVAL_JOB_ID --dest "$DATA_ROOT/runs/min80-on-min40"

python tools/gpu_jobs/stage.py predict --weights runs/min80-e50/best.pt --format csv \
  --data-root "$DATA_ROOT" --name min80-e50-predict
sbatch "$DATA_ROOT/jobs/min80-e50-predict/job.yaml"
gpu-fetch PREDICT_JOB_ID --dest "$DATA_ROOT/runs/min80-e50-predict"
```

제출용 파일은 `$DATA_ROOT/runs/min80-e50-predict/submission.csv`입니다. 작업 준비와 실행만으로 Kaggle에 제출되지는 않습니다. `--name`을 바꾸면 동일한 데이터셋과 학습 조건으로 새 작업을 준비할 수 있습니다.

## 4. Faster R-CNN

[COCO 사전 학습 가중치](../../docs/setup.md#faster-r-cnn-weights)를 준비한 뒤 아래 명령을 사용합니다. GPU 메모리 요청량은 학습 시 16 GiB입니다. 사전 점검은 `--epochs 1`로 실행하고 작업 경로의 `e50`도 `e1`로 바꿉니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
python tools/gpu_jobs/stage.py train --model fasterrcnn --dataset yolo-rev --epochs 50 --data-root "$DATA_ROOT"
sbatch "$DATA_ROOT/jobs/fasterrcnn-yolo-rev-e50/job.yaml"
```

결과를 받은 뒤 평가 / 추론 명령에도 `--model fasterrcnn`을 지정합니다. 모델마다 체크포인트 형식이 다릅니다. [결과 파일](../../docs/models.md#결과-파일)에서 두 모델의 공통 산출물과 모델별 기록을 확인할 수 있습니다.
