# PillBox4 모델 가이드

[실행 명령](../README.md#usage) / [환경과 가중치 준비](setup.md#gpu-training) / [학습 설정](#학습-설정) / [검출 후처리](#검출-후처리) / [결과 파일](#결과-파일)

## 모델 비교

검수한 공식 사진 232장(`yolo-rev`)을 학습 186장과 검증 46장으로 나눠 두 모델에 똑같이 사용했습니다. 학습 대상 56종 중 검증 사진에 등장하는 약제는 30종입니다. 두 모델 모두 50 epoch 동안 매 epoch 검증했고 각 모델의 Best로 공식 테스트 사진 842장을 추론했습니다.

| 항목 | YOLO26n | Faster R-CNN ResNet-50 FPN v2 |
|---|---:|---:|
| Best epoch | 49 / 50 | 47 / 50 |
| 내부 검증 mAP@0.75:0.95 | 0.9161 | 0.8844 |
| Kaggle Public | 0.65594 | 0.61257 |
| 장당 추론 시간 중앙값 | 16.76 ms | 33.67 ms |

이 조건에서 YOLO26n의 내부 검증 점수는 3.18%p 높았고 Kaggle Public 점수는 4.34%p 높았습니다. 입력 크기와 최적화 방식 및 후처리가 모델마다 달라 점수 차이에는 각 모델의 실행 설정도 영향을 줍니다.

**시간 측정** — 같은 NVIDIA RTX 6000 Ada Generation에서 `evaluate.py --benchmark`로 측정했습니다. 검증 사진 5장으로 준비 실행을 마친 뒤 46장을 한 장씩 처리했습니다. [측정 코드](../pillbox4/common/runtime.py)는 사진 파일을 읽고 디코딩한 뒤부터 입력 변환과 추론을 거쳐 최종 박스를 선택할 때까지의 시간을 기록합니다.

### Faster R-CNN 노트북과의 관계

[팀 노트북](../notebooks/Faster-RCNN-ybjin/Faster-RCNN-ybjin.ipynb)의 베이스라인을 바탕으로 [프로젝트 공통 명령](../README.md#training)에서 실행할 수 있게 구성했습니다.

| 조건 | 노트북 베이스라인 | `yolo-rev` 모델 비교 |
|---|---:|---:|
| 학습 / 검증 사진 | 174장 / 44장 | 186장 / 46장 |
| 학습 기간 | 30 epoch | 50 epoch |
| 검증 주기 | 2 epoch마다 | 매 epoch |

모델 비교에는 AI Hub 추가 사진과 의사 라벨 및 테스트 시 증강(TTA)을 사용하지 않았습니다. 데이터나 추론 조건을 바꾼 [노트북의 추가 실험](../notebooks/Faster-RCNN-ybjin/README.md#결과)은 해당 실험 안에서 비교합니다.

## 학습 설정

`train.py`에서 `--model`을 생략하면 YOLO26n을 사용합니다. `--dataset`을 생략하면 모델마다 기본값이 다르므로 두 모델을 비교할 때는 모두 `--dataset yolo-rev`를 지정합니다.

| 항목 | [YOLO26n 설정](../configs/yolo26n.yaml) | [Faster R-CNN 설정](../configs/fasterrcnn.yaml) |
|---|---|---|
| `--model` | `yolo26n` | `fasterrcnn` |
| 기본 데이터셋 | `min80` | `yolo-rev` |
| 초기 가중치 | [YOLO26n COCO 변환본](setup.md#checkpoint-conversion) | [torchvision COCO_V1](setup.md#faster-r-cnn-weights) |
| 기본 학습 기간 / 배치 크기 | 50 epoch / 16 | 50 epoch / 4 |
| 입력 크기 | 640 × 640 px | 학습 시 짧은 변 704~864 px / 평가 시 800 px / 긴 변 최대 1,333 px |
| 옵티마이저 / 초기 학습률 | AdamW / 0.001 | SGD / 0.005 |
| 가중치 감쇠 / 워밍업 | 0.0005 / 3 epoch | 0.0001 / 100 step |
| 시드 / 학습 정밀도 | 0 / AMP | 42 / AMP |

처음에는 `--epochs 1 --name smoke-yolo26n`처럼 모델별로 새 이름을 지정해 학습과 검증 및 파일 저장을 확인할 수 있습니다. [50 / 100 epoch 비교](../exps/yolo26-sykim/README.md#100-epoch--학습-기간-비교)에서는 `min40`과 `min80`을 각각 같은 초기 가중치부터 학습했습니다.

### YOLO26n

[PyTorch 모델](../pillbox4/yolo26/models/yolo26n.py)은 사전 학습한 특징 추출 계층을 불러오고 데이터셋의 약제 수에 맞춰 두 검출 헤드의 분류 출력층을 초기화합니다. 학습에는 one-to-many와 one-to-one 헤드를 모두 사용합니다. 박스 위치 / 클래스 / L1 손실 가중치는 각각 7.5 / 0.5 / 1.5입니다.

| 학습 사진 증강 | 설정 |
|---|---|
| 크기 조정 / 위치 이동 | 0.5~1.5배 / 가로와 세로 각각 ±10% |
| 좌우 반전 | 확률 50% |
| 색상 변화 | HSV 계수 H 0.015 / S 0.7 / V 0.4 |
| 모자이크 | 사진 4장 결합 / 확률 50% / 마지막 10 epoch 비활성화 |

### Faster R-CNN

[ResNet-50 FPN v2](../pillbox4/fasterrcnn/model.py)는 ResNet의 `layer2`부터 `layer4`까지 학습하고 약제 수에 배경 한 클래스를 더해 예측층을 교체합니다. 배경은 0번이므로 학습 시 YOLO 라벨의 클래스 인덱스에 1을 더합니다. 추론 결과는 원본 사진 좌표와 실제 약제 ID로 변환합니다.

학습 시 짧은 변은 704 / 736 / 768 / 800 / 832 / 864 px 중 하나로 설정합니다. 50% 확률로 180도 회전하고 밝기와 대비는 각각 0.2, 채도는 0.1 범위로 조정합니다. [학습 코드](../pillbox4/fasterrcnn/trainer.py)는 워밍업 후 코사인 학습률을 적용하며 AMP가 가중치 갱신을 건너뛴 경우 학습률도 유지합니다.

## 내부 검증과 공통 검증

두 모델 모두 FP32로 검증합니다. [평가 코드](../pillbox4/metrics.py)는 IoU 0.75 / 0.80 / 0.85 / 0.90 / 0.95에서 COCO 박스 AP를 평균합니다. 데이터셋의 전체 검증 사진에서 이 점수가 가장 높은 가중치를 `best.pt`로 저장하고 동점이면 더 이른 epoch를 유지합니다. `final.pt`는 마지막 epoch의 가중치입니다.

`min80`의 내부 검증 사진 681장은 `min40`의 검증 사진 332장과 추가 사진 349장으로 구성됩니다. 두 모델을 같은 사진에서 비교하려면 각각의 Best를 고른 뒤 평가할 때만 `--dataset min40`으로 통일합니다.

| 평가 목적 | 가중치 | 검증 사진 | mAP@0.75:0.95 |
|---|---|---|---:|
| min80 내부 성능 | min80 Best | min80 전체 681장 | 0.9782 |
| 보강 전 | min40 Best | min40 공통 332장 | 0.9832 |
| 보강 후 | min80 Best | min40 공통 332장 | 0.9888 |

아래 예시는 두 모델을 각각 50 epoch 학습한 경우입니다. 같은 검증 데이터와 같은 파일명(`best.pt`)을 사용하므로 `--name`으로 결과 폴더를 구분합니다.

```bash
python evaluate.py --dataset min80 --weights runs/min80-e50/best.pt --name min80-internal
python evaluate.py --dataset min40 --weights runs/min40-e50/best.pt --name min40-internal
python evaluate.py --dataset min40 --weights runs/min80-e50/best.pt --name min80-on-min40
```

[여섯 데이터셋의 전체 실험 결과](../exps/yolo26-sykim/README.md#실험-결과)에서 단계별 내부 검증 점수와 공통 검증 점수를 확인할 수 있습니다.

## 검출 후처리

두 모델 모두 약제 ID별로 IoU 0.5 기준의 NMS를 적용합니다. [공통 선택 코드](../pillbox4/predictor.py)는 유효한 후보를 신뢰도순으로 정렬해 사진 한 장당 최대 4개를 남깁니다.

| 단계 | YOLO26n | Faster R-CNN |
|---|---|---|
| 예측 | one-to-many 헤드 | RoI 예측층 |
| NMS 후 후보 수 상한 | 20개 | 100개 |
| 기본 선택 기준 | 신뢰도 0.05 이상 | 신뢰도 0.001 초과 |

YOLO26n은 0.05 이상인 후보가 없으면 더 낮은 기준(`fallback_conf=0.000001`)으로 얻은 유효 후보 중 가장 높은 한 개를 남깁니다. Faster R-CNN은 학습을 마친 뒤 Best에 0.05 기준도 적용해 `metrics.json`의 `best_at_005`에 기록합니다. 이 추가 평가에서는 0.05 이상인 후보가 없으면 0.001을 넘는 유효 후보 중 가장 높은 한 개를 남깁니다.

유효 후보가 전혀 없는 사진은 JSON의 `missing_ids`에서 확인할 수 있으며 공식 제출용 CSV 생성은 중단됩니다. [웹 데모](../demo/README.md#사진-처리와-표시-기준)에서는 화면에 박스를 표시할 때 별도의 신뢰도와 중복 제거 기준을 적용합니다.

## 결과 파일

학습 결과는 기본적으로 `$HOME/data/pillbox4/runs/<실행 이름>/`에 저장합니다. 예를 들어 `yolo-rev` 50 epoch의 기본 실행 이름은 YOLO26n이 `yolo-rev-e50`이고 Faster R-CNN이 `fasterrcnn-yolo-rev-e50`입니다. [원격 실행](../tools/gpu_jobs/README.md)에서는 같은 위치에 결과를 내려받습니다.

| 학습 결과 | 내용 |
|---|---|
| `best.pt` / `final.pt` | 약제 ID 순서를 포함한 Best / Final 가중치 |
| `metrics.json` / `predictions.json` | 두 가중치의 재평가 결과 / Best의 검증 예측 |
| `epoch-validation.json` / `results.csv` | epoch별 내부 검증 mAP / 손실과 검증 기록 |
| `class_map.json` / `config.yaml` / `environment.json` | 약제 ID 순서 / 학습 설정 / 실행 환경 |
| `runtime.json` | GPU 정보 / 최대 할당 메모리 / 가중치 갱신 횟수 / 마지막 검증까지 걸린 시간 |
| `training/results.csv` / `plots/` | YOLO26n의 학습과 검증 손실 원본 / 추이 그래프 |
| `latency.json` | Faster R-CNN 학습 후 Best의 장당 추론 시간 |

`evaluate.py`는 별도 폴더에 해당 가중치의 `metrics.json`과 `predictions.json`을 저장하며 두 모델 모두 `--benchmark`를 지정하면 `latency.json`도 생성합니다. [Kaggle 제출](setup.md#kaggle-submission)에는 `predict.py`로 생성한 CSV와 해당 학습의 `class_map.json`을 사용합니다.
