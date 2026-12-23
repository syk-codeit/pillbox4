# PillBox4

[실험 결과](#results) / [설치](#installation) / [데이터셋](#dataset) / [실행 방법](#usage) / [문서](#documentation)

## Overview

PillBox4는 사진 한 장에서 최대 네 개의 알약을 찾아 위치와 약제 ID를 예측하는 코드잇 AI 16기 4팀 프로젝트입니다.

검수한 공식 사진으로 YOLO26n과 Faster R-CNN을 비교했습니다. 이후 YOLO26n 학습 데이터에 AI Hub 사진을 단계별로 추가해 대상 약제를 56종에서 118종으로 늘렸습니다.

[![발표자료 PDF](https://img.shields.io/badge/%F0%9F%93%95_%EB%B0%9C%ED%91%9C%EC%9E%90%EB%A3%8C_PDF-C73A3A?style=for-the-badge)](docs/pillbox4-presentation.pdf) [![발표자료 WEB](https://img.shields.io/badge/%F0%9F%93%8A_%EB%B0%9C%ED%91%9C%EC%9E%90%EB%A3%8C_WEB-3155D5?style=for-the-badge)](https://codeit.siyooni-lab.com/projects/ai16-pill-detection/presentation.html) [![프로젝트 페이지](https://img.shields.io/badge/%F0%9F%8C%90_%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8_%ED%8E%98%EC%9D%B4%EC%A7%80-263B55?style=for-the-badge)](https://codeit.siyooni-lab.com/projects/ai16-pill-detection/) [![사진 분석 데모](https://img.shields.io/badge/%F0%9F%92%8A_%EC%82%AC%EC%A7%84_%EB%B6%84%EC%84%9D_%EB%8D%B0%EB%AA%A8-287970?style=for-the-badge)](https://codeit.siyooni-lab.com/projects/ai16-pill-detection/pillbox4-demo)

사진 분석 데모는 접속 인증이 필요합니다. [데모 실행 방법](demo/README.md)

### 협업 일지

| 팀원 | 모델 | 주요 실험 | 기록 |
|---|---|---|---|
| 김시윤 | YOLO26n | 라벨 검수 / 단계별 데이터 보강 / 오류 분석 | [📊&nbsp;Results](https://codeit.siyooni-lab.com/projects/ai16-pill-detection/#results) |
| 진영찬 | YOLO26 | 데이터 증강 / 해상도와 모델 크기 비교 / 앙상블 | [📄&nbsp;Notion](https://app.notion.com/p/433cbaeaf74f802296a0eae3cf2fe897) |
| 진유빈 | Faster&nbsp;R-CNN | TTA / 색상 보정과 증강 / 촬영 각도별 데이터 보강 | [📄&nbsp;Notion](https://app.notion.com/p/Faster-R-CNN-43db9368a0a081529e2dc4a633d07c40) / [📝&nbsp;협업&nbsp;일지](https://app.notion.com/p/43fb9368a0a081bda559c7ddff9a7784) |

## Results

두 모델을 `yolo-rev`로 50&nbsp;epoch씩 학습했고 검증 사진 46장에서 mAP@0.75:0.95가 가장 높은 가중치(Best)를 선택했습니다.

| 모델 | Best&nbsp;epoch | 내부&nbsp;검증 | Kaggle&nbsp;Public | 추론&nbsp;시간 |
|---|---:|---:|---:|---:|
| YOLO26n | 49 | **0.9161** | **0.6559** | **16.76&nbsp;ms** |
| Faster&nbsp;R-CNN | 47 | 0.8844 | 0.6126 | 33.67&nbsp;ms |

YOLO26n은 두 평가에서 모두 점수가 높았고 사진 한 장을 처리하는 데 걸린 시간은 Faster R-CNN의 약 절반이었습니다.

- Faster R-CNN은 ResNet-50 FPN v2를 사용했습니다.
- 추론 시간은 RTX 6000 Ada에서 배치 크기 1로 측정한 사진 한 장당 중앙값입니다. [측정 방법](docs/models.md#모델-비교)

**데이터 보강 결과** — `min80`으로 50&nbsp;epoch 학습한 YOLO26n은 48번째 epoch에서 내부 검증 mAP가 가장 높았습니다. 이 가중치로 검증 사진 681장에서 mAP 0.9782를 기록했고 Kaggle Public 점수는 **0.9976**이었습니다.

데이터셋마다 검증 사진이 달라 같은 사진으로 [보강 효과를 비교했습니다](docs/models.md#내부-검증과-공통-검증).

[검출 사례](https://codeit.siyooni-lab.com/projects/ai16-pill-detection/presentation.html#analysis)

## Installation

저장소를 내려받습니다. Faster R-CNN을 실행하려면 [모델 설정 파일](configs/fasterrcnn.yaml)이 필요합니다.

```bash
git clone https://github.com/syk-codeit/pillbox4.git
cd pillbox4
```

macOS / Linux에서는 프로젝트 루트에서 Python 3.13.18로 가상 환경을 만들고 공통 패키지를 설치합니다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

데이터 준비와 원격 작업 전송에는 공통 패키지만 필요합니다. 직접 학습 / 평가 / 추론하려면 [PyTorch와 torchvision](docs/setup.md#gpu-training)도 설치합니다.

[Windows 설정](docs/setup.md#venv-on-windows) / [Docker 실행](docs/setup.md#docker) / [VS Code Colab 설정](docs/setup.md#vs-code-colab)

## Dataset

[공식 데이터 다운로드](docs/setup.md#data-preparation)로 학습 사진 232장과 테스트 사진 842장을 준비합니다. 학습에는 아래 표의 **검수된 데이터셋**과 모델별 **사전 학습 가중치**가 별도로 필요합니다.

가중치 준비 방법은 [YOLO26n](docs/setup.md#checkpoint-conversion)과 [Faster R-CNN](docs/setup.md#faster-r-cnn-weights) 가이드를 참고하세요.

| `--dataset` | `datasets/` 하위 폴더 | 학습(장) | 검증(장) | 약제(종) |
|---|---|---:|---:|---:|
| yolo-rev | yolo-rev | 186 | 46 | 56 |
| min03 | yolo-rev-aihub-min03 | 270 | 68 | 118 |
| min10 | yolo-rev-aihub-min10 | 445 | 111 | 118 |
| min20 | yolo-rev-aihub-min20 | 719 | 180 | 118 |
| min40 | yolo-rev-aihub-min40 | 1,325 | 332 | 118 |
| min80 | yolo-rev-aihub-min80 | 2,720 | 681 | 118 |

### 데이터 폴더 구조

기본 데이터 경로는 `$HOME/data/pillbox4`입니다. 다른 위치를 사용한다면 각 명령에 `--data-root`를 지정합니다.

```text
$HOME/data/pillbox4/
├── datasets/
│   ├── yolo-rev/                # 검수한 공식 사진
│   ├── yolo-rev-aihub-min80/    # AI Hub 보강 예시
│   └── test/images/             # 공식 테스트 사진
├── weights/pytorch/
│   ├── yolo26n.pt
│   └── fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
├── kaggle/                      # 공식 ZIP과 압축 해제본
├── jobs/                        # 원격 작업 입력
└── runs/                        # 실행 결과
```

각 데이터셋의 `images/`와 `labels/` 아래에 `train/`과 `val/`을 둡니다. 데이터셋 최상위 폴더에는 `class_map.json`, `split.json`, `validation.json`을 함께 저장합니다.

보강 데이터셋은 직전 단계의 분할과 검증 정답도 대조합니다. 예를 들어 `min80` 학습에는 `min40`의 `split.json`과 `validation.json`이 추가로 필요합니다. [데이터 준비와 검사 항목](docs/setup.md#검수된-데이터셋)

## Usage

데이터와 가중치를 준비한 뒤 프로젝트 루트에서 실행합니다. 학습에는 GPU가 필요하며 평가와 추론에는 `--device cpu`도 사용할 수 있습니다.

### Training

같은 `yolo-rev` 데이터로 두 모델을 비교하려면 아래 두 명령을 실행합니다.

```bash
python train.py --model yolo26n --dataset yolo-rev --epochs 50 --device 0
python train.py --model fasterrcnn --dataset yolo-rev --epochs 50 --device 0
```

118종을 검출하는 YOLO26n 모델은 `min80`으로 학습합니다.

```bash
python train.py --model yolo26n --dataset min80 --epochs 50 --device 0
```

가중치는 `runs/<실행 이름>/`에 `best.pt`와 `final.pt`로 저장됩니다. 같은 조건으로 다시 학습할 때는 `--name`으로 새 실행 이름을 지정합니다.

[학습 설정](docs/models.md#학습-설정) / [결과 파일](docs/models.md#결과-파일)

### Evaluation

각 모델의 Best 가중치로 해당 데이터셋의 검증 사진을 평가합니다. `--benchmark`를 추가하면 추론 시간도 기록합니다.

```bash
python evaluate.py --model yolo26n --dataset yolo-rev \
  --weights runs/yolo-rev-e50/best.pt --benchmark
python evaluate.py --model fasterrcnn --dataset yolo-rev \
  --weights runs/fasterrcnn-yolo-rev-e50/best.pt --benchmark
python evaluate.py --model yolo26n --dataset min80 \
  --weights runs/min80-e50/best.pt
```

### Inference

사진 한 장의 예측을 JSON으로 저장하려면 `sample.png`를 실제 사진 경로로 바꿉니다.

```bash
python predict.py --model yolo26n --weights runs/min80-e50/best.pt \
  --source sample.png --output predictions.json
```

공식 테스트 사진 842장에 대한 제출용 CSV는 모델별로 생성합니다.

```bash
python predict.py --model yolo26n --weights runs/min80-e50/best.pt \
  --source datasets/test/images --format csv --output submission.csv

python predict.py --model fasterrcnn \
  --weights runs/fasterrcnn-yolo-rev-e50/best.pt \
  --source datasets/test/images --format csv --output fasterrcnn.csv
```

상대 경로로 지정한 가중치와 `datasets/` 또는 `runs/`로 시작하는 입력은 데이터 루트에서 찾습니다. 그 밖의 입력과 `--output`은 현재 작업 폴더 기준입니다.

CSV 생성 후 [파일 검사와 Kaggle 제출](docs/setup.md#kaggle-submission)을 별도로 진행합니다.

### Remote GPU

아래 명령은 코드와 입력을 묶어 원격 GPU 작업 폴더를 만듭니다. 작업 제출과 결과 다운로드는 [원격 실행 가이드](tools/gpu_jobs/README.md)를 따르세요.

```bash
python tools/gpu_jobs/stage.py train --model yolo26n \
  --dataset min80 --epochs 50
python tools/gpu_jobs/stage.py train --model fasterrcnn \
  --dataset yolo-rev --epochs 50
```

## Repository Structure

| 경로 | 역할 |
|---|---|
| `train.py` / `evaluate.py` / `predict.py` | 학습 / 평가 / 추론 |
| [pillbox4/](pillbox4/) | 공통 데이터 처리와 평가 / 두 모델 구현 |
| [configs/](configs/) / [tests/](tests/) | 모델 설정과 데이터셋 목록 / 단위 테스트 |
| [scripts/](scripts/) / [tools/](tools/) | 데이터 준비와 제출 / 라벨 검수와 원격 실행 |
| [demo/](demo/) / [docs/](docs/) | 사진 분석 웹 데모 / 실행 및 모델 가이드 |
| [exps/](exps/) / [notebooks/](notebooks/) | 실험 코드 / 분석 노트북 |

## Documentation

- **실행** — [환경과 데이터 준비](docs/setup.md) / [모델별 학습과 추론](docs/models.md) / [원격 GPU](tools/gpu_jobs/README.md) / [웹 데모](demo/README.md)
- **실험** — [CVAT 라벨 검수](tools/cvat/README.md) / [Ultralytics YOLO26 실험](exps/yolo26-sykim/README.md) / [Faster R-CNN 노트북](notebooks/Faster-RCNN-ybjin/README.md)
- **대회** — [Kaggle 대회](https://www.kaggle.com/competitions/ai-16-object-detection/overview) / [데이터 안내](https://www.kaggle.com/competitions/ai-16-object-detection/data) / [평가 지표와 제출 형식](https://www.kaggle.com/competitions/ai-16-object-detection/overview/evaluation)
- **협업** — [코드잇 초급 프로젝트 가이드](https://codeit.notion.site/AI-1b36fd228e8d80bd9f6dc99b409f952c) / [PillBox4 팀 작업 문서](https://docs.google.com/document/d/1cWXk9ELa3ri1N6nqGt3_7bECJ93PyhhcPHLe0e6VRwc/edit)

## License

PillBox4의 YOLO26n 모델과 학습 / 추론 코드는 [Ultralytics YOLO26 v8.4.230](https://github.com/ultralytics/ultralytics/tree/5e726e9c57209907d7a0d2dd91307c1863a18268)을 바탕으로 약제 검출에 맞게 수정했습니다. 원본 코드의 라이선스는 [GNU AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/5e726e9c57209907d7a0d2dd91307c1863a18268/LICENSE)입니다.
