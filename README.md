# PillBox4

사진 속 경구약제의 종류와 위치를 검출하는 코드잇 AI 16기 4팀 프로젝트입니다. 공식 데이터를 준비하고 COCO 라벨을 점검한 뒤 임시 제출 CSV를 검증하거나 YOLO26n 또는 Faster R-CNN으로 공식 테스트 이미지의 예측을 생성할 수 있습니다.

[데이터셋](#dataset) / [학습](#training) / [Faster R-CNN](#faster-r-cnn) / [검증](#evaluation) / [추론](#inference) / [결과](#results) / [사진 분석 데모](demo/README.md)

## Installation

팀 저장소를 내려받고 프로젝트 폴더로 이동합니다.

```bash
git clone https://github.com/syk-codeit/pillbox4.git
cd pillbox4
```

macOS와 Linux에서는 Python **3.13.18**로 가상 환경을 만들고 의존성을 설치합니다.

```bash
python3.13 --version
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

데이터 준비와 원격 GPU 작업 전송에는 위 설치로 충분합니다. 이 컴퓨터에서 직접 학습하거나 추론하려면 [GPU 환경 설정](docs/setup.md#gpu-training)에 따라 PyTorch와 torchvision을 추가로 설치합니다.

Windows에서는 실행 가이드의 [venv on Windows](docs/setup.md#venv-on-windows)를 따릅니다. [Docker](docs/setup.md#docker)와 [VS Code Colab](docs/setup.md#vs-code-colab) 실행 절차도 같은 가이드에 있습니다.

## Getting Started

[Kaggle 인증 절차](docs/setup.md#kaggle-authentication)를 마친 뒤 아래 명령을 같은 터미널에서 실행합니다.

### Data Preparation

**1. 데이터 다운로드** — `DATA_ROOT/kaggle/`에 공식 ZIP을 내려받아 학습 사진 232장과 테스트 사진 842장을 풀고 제출용 사진 842장을 `datasets/test/images/`에 준비합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
with_kaggle python scripts/prepare_dataset.py --data-root "$DATA_ROOT"
```

**2. 데이터 점검** — 실행 폴더를 만들고 COCO 라벨 점검 결과, 클래스별 집계와 바운딩 박스 예시를 저장합니다.

```bash
RUN_DIR="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-dummy-venv"

python scripts/inspect_dataset.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR" \
  --source-revision "$(git rev-parse HEAD)"
```

### Generate a Dummy Submission CSV

위에서 만든 실행 폴더에 임시 제출용 CSV를 생성하고 형식을 검증합니다.

```bash
python scripts/generate_dummy_submission.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

이 CSV는 제출 형식 확인용입니다. 학습한 모델의 예측 결과는 [Kaggle Submission](#kaggle-submission) 절차로 제출합니다.

## 약제 검출

사진 한 장에서 최대 네 개의 알약을 찾고 각 박스를 약제 ID와 연결합니다. 학습에는 검수된 데이터셋 하나와 사전 학습 가중치가 필요합니다. 위의 공식 데이터 준비 명령으로는 보강 데이터셋이 생성되지 않습니다.

### Dataset

| 학습 인자 | 데이터셋 | 학습 | 검증 | 약제 수 | 학습 epoch |
|---|---|---:|---:|---:|---:|
| yolo-rev | yolo-rev | 186 | 46 | 56 | 50 |
| min03 | yolo-rev-aihub-min03 | 270 | 68 | 118 | 50 |
| min10 | yolo-rev-aihub-min10 | 445 | 111 | 118 | 50 |
| min20 | yolo-rev-aihub-min20 | 719 | 180 | 118 | 50 |
| min40 | yolo-rev-aihub-min40 | 1,325 | 332 | 118 | 50 / 100 |
| min80 | yolo-rev-aihub-min80 | 2,720 | 681 | 118 | 50 / 100 |

각 폴더에 `images/train` / `images/val`과 대응하는 `labels/train` / `labels/val`을 둡니다. `class_map.json`은 모델 클래스 순서에 대응하는 약제 ID 목록입니다. `split.json`은 학습과 검증에 배정된 사진 및 체크섬을 담고 `validation.json`은 COCO 형식의 검증 정답입니다.

[데이터셋 목록](configs/datasets.json)에 등록된 파일의 체크섬과 학습 / 검증 간 사진 및 약제 조합 중복을 학습 전에 검사합니다. 보강 데이터셋을 학습하려면 직전 단계의 `split.json`과 `validation.json`도 필요합니다. 학습 코드는 지정한 폴더에서 YOLO 라벨과 사진을 직접 읽습니다.

### Training

`train.py` / `evaluate.py` / `predict.py`는 `--model yolo26n`(기본값)과 `--model fasterrcnn`을 지원합니다. 데이터 검수 / 약제 ID 변환 / COCO 평가 / CSV 검사는 공통으로 사용하며 모델 구조와 학습 방식은 [YOLO26n](pillbox4/yolo26)과 [Faster R-CNN](pillbox4/fasterrcnn)으로 구분합니다. 학습 데이터셋을 생략하면 YOLO26n은 `min80`을 사용하고 Faster R-CNN은 `yolo-rev`를 사용합니다.

#### YOLO26n

[PyTorch 모델](pillbox4/yolo26/models/yolo26n.py)은 사전 학습 가중치에서 특징을 추출하는 계층을 불러오고 약제 수에 맞춰 두 검출 헤드의 분류 출력층을 초기화합니다. 학습에는 두 헤드를 모두 사용합니다. [설정 파일](configs/yolo26n.yaml)에서 색상 조정 / 이동 / 크기 조정 / 좌우 반전 / 모자이크를 설정합니다. 모자이크는 마지막 10 epoch 동안 사용하지 않습니다.

학습에는 `weights/pytorch/yolo26n.pt`가 필요합니다. 원본 가중치만 있다면 [가중치 변환 안내](docs/setup.md#checkpoint-conversion)를 따르세요. 학습 결과에는 모델 파라미터와 약제 ID 순서를 함께 저장합니다.

#### Local GPU Training

[NVIDIA GPU 환경 설정](docs/setup.md#gpu-training)을 마치고 프로젝트 루트에서 실행합니다. 데이터 루트의 기본값은 `$HOME/data/pillbox4`입니다. 다른 위치를 사용할 때는 모든 명령에 같은 `--data-root`를 지정합니다.

```bash
python train.py --dataset min80 --epochs 50 --device 0
```

학습을 점검할 때는 `python train.py --dataset yolo-rev --epochs 1`을 사용합니다. 100 epoch 비교는 `min40`과 `min80`에서 각각 `--epochs 100`으로 같은 사전 학습 가중치부터 시작합니다. 이미 결과가 있는 경우 `--name`으로 새 실행 이름을 지정합니다.

#### Remote GPU Training

GPU가 없는 작업 PC에서는 [원격 실행 가이드](tools/gpu_jobs/README.md)에 따라 입력을 준비하고 작업을 전송합니다. 세 명령 모두 직접 실행과 같은 Python 파일과 [학습 / 추론 설정](configs/yolo26n.yaml)을 사용합니다.

### Faster R-CNN

[팀 노트북](notebooks/Faster-RCNN-ybjin/Faster-RCNN-ybjin.ipynb)의 ResNet-50 FPN v2 베이스라인을 검수된 `yolo-rev`에 적용합니다. 기존 실험의 학습 174장 / 검증 44장과 30 epoch / 2 epoch마다 평가하는 조건을 학습 186장 / 검증 46장과 50 epoch / 매 epoch 평가로 변경했습니다. 검증 사진에는 학습 대상 56종 중 30종이 등장합니다. AI Hub 추가 사진과 의사 라벨 및 TTA는 사용하지 않습니다.

기존 GPU 환경에서 torchvision의 COCO_V1 가중치를 준비합니다. 학습 시 [설정 파일](configs/fasterrcnn.yaml)에 기록된 SHA-256을 확인하며 GPU 작업 중에는 인터넷 연결이 필요하지 않습니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
mkdir -p "$DATA_ROOT/weights/pytorch"
FILE=fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
curl -fL "https://download.pytorch.org/models/$FILE" -o "$DATA_ROOT/weights/pytorch/$FILE"
python train.py --model fasterrcnn --dataset yolo-rev --epochs 50 --device 0
python evaluate.py --model fasterrcnn --dataset yolo-rev --benchmark \
  --weights runs/fasterrcnn-yolo-rev-e50/best.pt
python predict.py --model fasterrcnn --weights runs/fasterrcnn-yolo-rev-e50/best.pt \
  --format csv --source datasets/test/images --output fasterrcnn.csv
```

학습 시 배경에 0번을 배정하고 YOLO 라벨의 클래스 인덱스에 1을 더합니다. 검출 결과는 원본 사진 좌표와 실제 약제 ID로 변환합니다. 입력 크기는 학습 시 짧은 변 704~864px 중 여섯 크기를 사용하고 평가 시 800px로 고정합니다. 긴 변은 최대 1,333px입니다. 학습 시 180도 회전과 밝기 / 대비 / 채도 변화를 적용합니다.

배치 4로 SGD와 100 step 워밍업 후 코사인 학습률을 사용합니다. AMP가 가중치 갱신을 건너뛰면 학습률도 그대로 유지합니다. 검증에는 FP32와 클래스별 NMS를 사용하며 신뢰도 0.001을 넘는 후보를 최대 4개 남깁니다. Best 선정 후 같은 가중치로 신뢰도 0.05 이상인 후보만 남긴 결과도 `metrics.json`에 기록합니다. 이때 0.05 이상이 없으면 0.001을 넘는 후보 중 가장 높은 1개를 사용합니다.

### Evaluation

두 모델 모두 매 epoch마다 해당 데이터셋의 전체 검증 사진으로 COCO 박스 AP를 계산합니다. IoU 0.75부터 0.95까지 0.05 간격의 다섯 기준으로 계산한 mAP가 가장 높은 가중치를 `best.pt`로 저장합니다. 동점이면 먼저 기록한 epoch를 유지합니다. `final.pt`는 마지막 epoch의 가중치입니다.

```bash
python evaluate.py --dataset min80 --weights runs/min80-e50/best.pt --name min80-internal
python evaluate.py --dataset min40 --weights runs/min80-e50/best.pt --name min80-on-min40
python evaluate.py --dataset min40 --weights runs/min40-e50/best.pt --name min40-internal
```

첫 명령은 min80의 내부 검증 681장으로 채점합니다. 아래 두 명령은 min40과 min80을 모두 학습한 뒤 동일한 min40 검증 사진 332장에서 데이터 보강 효과를 비교합니다. 약제 ID는 각 가중치의 클래스 순서로 복원합니다.

평가 명령에 `--benchmark`를 지정하면 처음 최대 5장을 준비 실행한 뒤 검증 사진을 한 장씩 처리한 시간을 `latency.json`에 저장합니다. 파일 읽기 시간은 제외하고 입력 변환부터 검출 선택까지 측정합니다. 학습 시 `runtime.json`에는 GPU 모델 / 최대 할당 메모리 / 실제 파라미터 갱신 횟수 / 마지막 검증까지의 경과 시간을 기록합니다.

### Inference

```bash
python predict.py --weights runs/min80-e50/best.pt --source sample.png --output predictions.json
python predict.py --weights runs/min80-e50/best.pt --source datasets/test/images --format csv --output submission.csv
```

상대 경로로 지정한 가중치와 `datasets/` 아래의 사진은 데이터 루트에서 찾습니다. 단일 사진과 `--output`에 지정한 파일은 현재 작업 폴더를 기준으로 합니다.

YOLO26n 추론은 one-to-many 헤드의 예측에 약제 ID별 NMS(IoU 0.5)를 적용합니다. 유효한 검출 중 신뢰도 5% 이상을 높은 순서로 최대 네 개 선택합니다. 기준을 넘는 검출이 없으면 유효 후보 중 신뢰도가 가장 높은 한 개를 남깁니다. 후보 자체가 없는 사진은 JSON에 누락으로 표시하고 공식 제출용 CSV 생성은 중단합니다.

### Kaggle Submission

**1. 모델 예측 CSV 검사** — 프로젝트 루트에서 위 추론 명령으로 만든 `submission.csv`를 검사합니다. 공식 테스트 사진 842장과 학습에 사용한 클래스 매핑이 필요합니다. 아래 세 단계는 같은 터미널에서 진행합니다.

```bash
DATA_ROOT="$HOME/data/pillbox4"
RUN="$DATA_ROOT/runs/min80-e50"
CSV="$PWD/submission.csv"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --class-map "$RUN/class_map.json" --csv "$CSV"
```

**2. Kaggle 제출** — [Kaggle 인증](docs/setup.md#kaggle-authentication)을 마치고 [Team 탭](https://www.kaggle.com/competitions/ai-16-object-detection/team)에서 본인 계정이 **PillBox4** 소속인지 확인합니다. `YOUR_KAGGLE_USERNAME`을 본인 사용자명으로 바꾼 뒤 한 번만 실행합니다. `--csv`를 생략하면 스크립트가 임시 CSV를 찾습니다.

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

### Results

결과는 기본적으로 `$DATA_ROOT/runs/<실행 이름>/`에 저장됩니다. 원격 실행에서는 이 위치로 결과를 가져옵니다.

| 파일 | 내용 |
|---|---|
| `best.pt` / `final.pt` | 내부 검증으로 선택한 가중치 / 마지막 가중치 |
| `metrics.json` / `predictions.json` | 두 가중치의 재평가 점수 / Best 검증 예측 |
| `class_map.json` / `config.yaml` / `environment.json` | 약제 ID 순서 / 학습 및 증강 설정 / 실행 환경 |
| `results.csv` / `plots/` | epoch별 검증 mAP와 학습 / 검증 박스 위치 손실, 클래스 손실, L1 손실 |
| `training/` | epoch별 학습 / 검증 손실 원본 CSV |

제출에는 실행 폴더 최상단의 `best.pt`를 사용합니다. [실험 기록](exps/yolo26-sykim/README.md)에서 여섯 데이터셋의 학습 결과를 확인할 수 있습니다.

## 데이터 폴더 구조

코드는 저장소에서 실행하고 사진과 가중치 및 실행 결과는 `DATA_ROOT` 아래에 보관합니다.

```text
$HOME/data/pillbox4/
├── datasets/
│   ├── yolo-rev/
│   ├── yolo-rev-aihub-min03/
│   ├── yolo-rev-aihub-min10/
│   ├── yolo-rev-aihub-min20/
│   ├── yolo-rev-aihub-min40/
│   ├── yolo-rev-aihub-min80/
│   └── test/images/             # 공식 테스트 사진 842장
├── weights/pytorch/
│   ├── yolo26n.pt               # 학습 초기 가중치
│   ├── manifest.json            # 변환 전후 체크섬과 모델 정보
│   └── min80/e50/               # 변환한 best.pt / final.pt 예시
├── jobs/                        # 원격 실행용 입력과 코드
├── runs/                        # 새 학습과 추론 결과
├── kaggle/                      # 공식 ZIP과 압축 해제본
├── aihub/                       # AI Hub 원본 자료
└── archive/                     # 이전 데이터셋과 검수 및 실험 기록
```

`prepare_dataset.py`는 공식 원본과 `datasets/test/images/`를 준비합니다. 학습에 사용하는 [검수된 데이터셋 6개](exps/yolo26-sykim/README.md#데이터셋)와 사전 학습 가중치는 별도로 준비합니다. 학습과 제출에 `archive/`는 필요하지 않습니다.

## Repository Structure

```text
pillbox4/
├── train.py                         # 모델 학습
├── evaluate.py                      # 가중치 평가
├── predict.py                       # 추론 / CSV 생성
├── configs/                         # 모델 설정 / 데이터셋 목록
├── pillbox4/                        # 데이터 로딩 / 학습 / 평가 / 추론
├── tools/                           # CVAT / 원격 GPU 작업 준비
├── tests/                           # 단위 테스트
├── exps/
│   └── yolo26-sykim/                # YOLO26n 학습 / 검증 / 테스트 추론
├── docs/
│   └── setup.md                     # 환경 설정과 Kaggle 제출 절차
├── notebooks/
│   └── pillbox4_quickstart.ipynb      # VS Code Colab 실행 노트북
├── scripts/
│   ├── prepare_dataset.py            # 공식 데이터 다운로드 / 테스트 사진 준비
│   ├── inspect_dataset.py            # COCO 라벨 점검과 박스 시각화
│   ├── generate_dummy_submission.py  # 검증용 임시 CSV 생성
│   ├── submit_to_kaggle.py            # CSV 검증 / 제출 / 채점 조회
│   └── dataset.py                    # 데이터 준비 스크립트 호환 모듈
├── Dockerfile                        # Docker 실행 이미지 정의
└── requirements.txt                 # 데이터 준비 / 학습 / 평가 / 추론 공통 패키지
```

데이터 점검 코드는 `scripts/inspect_dataset.py`에서 시작할 수 있고 VS Code Colab에서는 `notebooks/pillbox4_quickstart.ipynb`를 엽니다.

## Documentation

- [실행 가이드](docs/setup.md) — Kaggle 인증 / Windows venv / Docker / VS Code Colab / 제출 및 채점 조회
- [Kaggle 대회](https://www.kaggle.com/competitions/ai-16-object-detection/overview)
- [Kaggle 데이터 안내](https://www.kaggle.com/competitions/ai-16-object-detection/data)
- [Kaggle 평가지표 및 제출 형식](https://www.kaggle.com/competitions/ai-16-object-detection/overview/evaluation)
- [코드잇 초급 프로젝트 가이드](https://codeit.notion.site/AI-1b36fd228e8d80bd9f6dc99b409f952c)

팀 논의와 작업 기록은 [PillBox4 팀 작업 문서](https://docs.google.com/document/d/1cWXk9ELa3ri1N6nqGt3_7bECJ93PyhhcPHLe0e6VRwc/edit)에 정리하고 코드 변경은 `main`을 대상으로 PR을 열어 검토받습니다.

## License

PillBox4의 YOLO26n 모델과 학습 / 추론 코드는 [Ultralytics YOLO26 v8.4.230](https://github.com/ultralytics/ultralytics/tree/5e726e9c57209907d7a0d2dd91307c1863a18268)을 바탕으로 약제 검출에 맞게 수정했습니다. 원본 코드의 라이선스는 [GNU AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/LICENSE)입니다.
