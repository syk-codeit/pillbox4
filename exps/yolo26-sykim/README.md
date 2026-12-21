# PillBox4 / YOLO26n 약제 검출

이 문서는 Ultralytics 기반 실험의 설정과 결과를 다룹니다. 프로젝트 루트의 PyTorch 구현으로 실행하려면 [학습 / 평가 / 추론](../../README.md#usage)과 [모델 가이드](../../docs/models.md)를 참고하세요.

공식 사진 232장에 AI Hub 사진을 단계적으로 추가한 여섯 데이터셋으로 약제 검출 성능을 비교했습니다. 각 모델은 동일한 YOLO26n 사전 학습 가중치에서 시작해 50 epoch씩 학습했습니다.

> **Kaggle Public 0.6559 → 0.9976**
>
> 학습 대상은 56종에서 118종으로 늘었고 전체 사진은 232장에서 3,401장으로 늘었습니다. min80은 총 50 epoch 중 내부 검증 점수가 가장 높았던 **48번째 epoch**의 가중치로 제출했습니다.

[실험 결과](#실험-결과) / [데이터셋](#데이터셋) / [학습 설정](#학습-설정) / [실행 가이드](#실행-가이드) / [Kaggle 제출](#kaggle-제출)

## 실험 결과

### 50 epoch / 데이터셋별 성능

각 데이터셋의 전체 내부 검증에서 `mAP@0.75:0.95`가 가장 높은 가중치를 **Best**로 선택하고 동점이면 더 이른 epoch를 택합니다. **Final**은 마지막 epoch의 가중치입니다.

| 데이터셋 | Best epoch | 내부 Best | 내부 Final | Kaggle Public |
| --- | ---: | ---: | ---: | ---: |
| yolo-rev | 49 | 0.9161 | 0.9161 | 0.6559 |
| min03 | 48 | 0.8237 | 0.8199 | 0.8903 |
| min10 | 47 | 0.9377 | 0.9361 | 0.9740 |
| min20 | 50 | 0.9680 | 0.9680 | 0.9811 |
| min40 | 40 | 0.9832 | 0.9827 | 0.9878 |
| **min80** | **48** | 0.9782 | 0.9775 | **0.9976** |

각 데이터셋의 Best로 공식 테스트 사진 842장을 추론하고 전체 예측을 Kaggle에 제출했습니다. 점수는 소수점 넷째 자리까지 표시합니다.

### 50 epoch / 같은 사진에서 비교한 보강 효과

데이터셋마다 내부 검증 사진이 달라 **보강 전후 두 모델의 Best를 같은 사진으로 채점**했습니다. 예를 들어 min80의 Best는 681장으로 선택한 뒤 min40과 공통인 332장에서 비교했습니다.

| 보강 전 → 보강 후 | 공통 검증 | 보강 전 | 보강 후 | 차이 (%p) |
| --- | ---: | ---: | ---: | ---: |
| yolo-rev → min03 | 46장 | 0.9161 | 0.9440 | +2.79 |
| min03 → min10 | 68장 | 0.8237 | 0.9287 | +10.51 |
| min10 → min20 | 111장 | 0.9377 | 0.9616 | +2.39 |
| min20 → min40 | 180장 | 0.9680 | 0.9802 | +1.21 |
| min40 → min80 | 332장 | 0.9832 | 0.9888 | +0.55 |

차이는 반올림 전 점수로 계산했습니다.

### 100 epoch / 학습 기간 비교

min40과 min80은 동일한 사전 학습 가중치에서 시작해 100 epoch씩 별도로 학습했습니다. 각 데이터셋의 50 epoch와 100 epoch 성능은 같은 내부 검증 사진으로 비교했습니다. 100 epoch 모델은 Kaggle에 제출하지 않았습니다.

| 데이터셋 | 내부 Best (50 epoch) | 내부 Best (100 epoch) | Best epoch (100) | 내부 Final (100) | 공통 검증 Best (100) |
| --- | ---: | ---: | ---: | ---: | ---: |
| min40 | 0.9832 | **0.9874** | 99 | 0.9870 | 0.9824 (180장) |
| min80 | 0.9782 | **0.9817** | 86 | 0.9808 | 0.9912 (332장) |

## 데이터셋

`yolo-rev`는 공식 사진의 라벨을 검수한 데이터셋입니다. `min` 뒤의 숫자는 학습과 검증 사진을 합쳐 **약제 한 종류당 확보하려는 최소 사진 수**를 뜻합니다.

| 데이터셋 | 학습 사진 | 검증 사진 | 전체 사진 | 학습 약제 | 검증 약제 |
| --- | ---: | ---: | ---: | ---: | ---: |
| yolo-rev | 186 | 46 | 232 | 56종 | 30종 |
| min03 | 270 | 68 | 338 | 118종 | 101종 |
| min10 | 445 | 111 | 556 | 118종 | 117종 |
| min20 | 719 | 180 | 899 | 118종 | 118종 |
| min40 | 1,325 | 332 | 1,657 | 118종 | 118종 |
| min80 | 2,720 | 681 | 3,401 | 118종 | 118종 |

**min80의 예외** — 118종 중 117종은 사진이 80장 이상이고 3483번은 학습 27장과 검증 18장을 합쳐 45장입니다.

반복 촬영한 사진으로 검증 성능이 과대평가되는 것을 막기 위해 같은 약제 조합은 학습과 검증 중 한쪽에만 배정합니다. 사진을 추가할 때는 앞 단계의 배정을 유지하고 [prepare.py](scripts/prepare.py)로 사진과 라벨의 해시 / 조합 중복 / 공통 검증 정답을 확인합니다.

## 학습 설정

| 항목 | 설정 |
| --- | --- |
| 실행 환경 | Ultralytics 8.4.230 / PyTorch 2.10.0 / CUDA 12.8 |
| 입력과 학습 | 입력 크기 640 / 배치 16 / 시드 0 / AMP 사용 / 조기 종료 해제 |
| 최적화 | AdamW / 초기 학습률 0.001 / 선형 감소 / 워밍업 3 epoch / 가중치 감쇠 0.0005 |
| 데이터 증강 | HSV 변화 / 이동 0.1 / 크기 조절 0.5 / 좌우 반전 확률 0.5 |
| Mosaic | 확률 0.5 / 마지막 10 epoch에서 해제 / MixUp과 Copy-Paste 미사용 |
| 검증 | FP32 / 기본 검증 배치 32 / Best 선택용 추론 배치 16 |

<details>
<summary>검증 지표와 추론 기준</summary>

- **검증 지표** — IoU 0.75부터 0.95까지 0.05 간격으로 다섯 번 계산한 AP를 평균합니다. [채점 코드](scripts/metrics.py)
- **가중치 확인** — 각 epoch에서 전체 내부 검증을 채점하고 학습이 끝나면 Best와 Final을 내부 검증 사진과 직전 데이터셋의 검증 사진으로 다시 채점합니다.
- **예측 선택** — [추론 코드](scripts/run.py)는 신뢰도 임계값 `0.000001`로 후보를 최대 20개까지 얻은 뒤 신뢰도 5% 이상인 유효한 박스를 높은 점수순으로 최대 4개 남깁니다.
- **예측이 없는 경우** — 신뢰도 5% 이상인 박스가 없으면 유효한 후보 중 1위를 남기고 유효한 후보도 없으면 테스트 CSV 생성을 중단합니다.

</details>

## 실행 가이드

LUDO GPU를 예약할 수 있는 Linux 환경에서 [Python 환경 설치](../../README.md#installation)와 [공식 데이터 다운로드](../../docs/setup.md#data-preparation)를 마친 뒤 저장소 루트에서 아래 명령을 실행합니다.

| 순서 | 대상 | 실행 범위 |
| --- | --- | --- |
| 사전 실행 | `yolo-rev` | 1 epoch로 검증과 가중치 저장 확인 |
| 기본 실험 | 여섯 데이터셋 | 각 50 epoch 학습 → 내부 검증 → Kaggle 제출용 CSV 생성 |
| 추가 비교 | `min40` / `min80` | 각 100 epoch 학습 → 내부 검증과 공통 검증 |

### 1. 환경과 입력 준비

여섯 데이터셋의 50 epoch 결과를 한곳에서 확인할 수 있도록 아래 설정은 한 번만 실행하고 전체 실험에서 같은 `RUN_DIR`을 사용합니다.

```bash
EXP=exps/yolo26-sykim
DATA_ROOT="$HOME/data/pillbox4"
RUN_DIR="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-yolo26n"
git submodule update --init "$EXP/ultralytics"
```

[데이터 폴더 구조](../../README.md#데이터-폴더-구조)에 맞춰 `DATA_ROOT/datasets/`에 학습용 데이터셋 6개와 공식 테스트 사진을 준비합니다.

<details>
<summary>필수 파일과 데이터셋 폴더 구조</summary>

```text
datasets/
├── yolo-rev/
├── yolo-rev-aihub-min03/
├── yolo-rev-aihub-min10/
├── yolo-rev-aihub-min20/
├── yolo-rev-aihub-min40/
├── yolo-rev-aihub-min80/
└── test/images/
```

학습용 폴더마다 `images/train/`과 `images/val/`에 사진을 두고 `labels/train/`과 `labels/val/`에 같은 번호의 YOLO 라벨을 둡니다. 폴더 최상단에는 `dataset.yaml` / `class_map.json` / `split.json` / `validation.json`을 둡니다.

`test/images/`에는 이미지 ID를 파일명으로 사용한 PNG 842장만 둡니다. [공식 데이터 준비 명령](../../docs/setup.md#data-preparation)이 이 폴더를 생성합니다.

| 경로 | 용도 |
| --- | --- |
| `weights/yolo26n.pt` | [YOLO26n 사전 학습 가중치](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) |
| `datasets/test/images/` | Kaggle 제출용 추론 입력 |
| `kaggle/` | 공식 데이터 원본과 제출 CSV 검증에 필요한 클래스 정보 |
| `runs/` | 실행별 학습 가중치 / 검증 점수 / 제출 CSV |

</details>

<details>
<summary>GPU 서버에 실행 이미지가 없을 때만 빌드</summary>

[config.json](config.json)에 지정한 GPU 이미지가 서버에 없으면 [Dockerfile](Dockerfile)로 빌드합니다. 학습 인자와 입력 파일의 체크섬도 같은 설정 파일에서 확인할 수 있습니다.

```bash
docker -H ssh://ludo-lab-sykim build -t pillbox4-yolo26:torch210-cu128-5e726e9-r1 "$EXP"
```

</details>

### 2. 사전 실행

```bash
python "$EXP/scripts/stage_job.py" smoke --dataset yolo-rev --epochs 1 \
  --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
sbatch "$RUN_DIR/yolo-rev/e1/smoke/job.yaml"
```

`sbatch`가 반환한 작업 ID로 `sacct -j 작업ID`에서 완료 여부를 확인합니다. 각 작업이 끝나면 `gpu-fetch` 명령의 `SMOKE_JOB_ID` / `TRAIN_JOB_ID` / `INFER_JOB_ID`를 실제 작업 ID로 바꿉니다.

```bash
gpu-fetch SMOKE_JOB_ID --dest "$RUN_DIR/yolo-rev/e1/smoke/result"
```

### 3. 학습

`DATASET`에 `yolo-rev` / `min03` / `min10` / `min20` / `min40` / `min80`을 차례로 넣고 각 데이터셋에서 **3~4단계**를 반복합니다.

```bash
DATASET=yolo-rev
EPOCHS=50
RUN="$RUN_DIR/$DATASET/e$EPOCHS"
python "$EXP/scripts/stage_job.py" train --dataset "$DATASET" --epochs "$EPOCHS" \
  --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
sbatch "$RUN/train/job.yaml"
```

학습이 끝나면 결과를 가져옵니다.

```bash
gpu-fetch TRAIN_JOB_ID --dest "$RUN/train/result"
```

<details>
<summary>학습 결과 파일 확인</summary>

| `train/result/` 아래 파일 | 내용 |
| --- | --- |
| `best.pt` / `selected-internal.pt` | 내부 검증으로 선택한 동일한 가중치 |
| `final.pt` | 마지막 epoch의 가중치 |
| `epoch-validation.json` | epoch별 내부 검증 점수 |
| `report.json` | Best와 Final의 재채점 결과 |
| `training/results.csv` | 학습과 검증의 박스 위치 / 클래스 / L1 손실과 기본 검증 지표 |

</details>

### 4. Kaggle 제출용 추론

테스트 추론에는 내부 검증으로 선택한 **`train/result/best.pt`**를 사용하며 실행 전에 가중치 해시와 클래스 순서를 확인합니다. Ultralytics가 자체 기준으로 저장하는 가중치의 경로는 `training/weights/best.pt`입니다.

```bash
python "$EXP/scripts/stage_job.py" infer --dataset "$DATASET" --epochs "$EPOCHS" \
  --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
sbatch "$RUN/infer/job.yaml"
```

추론이 끝나면 결과를 가져옵니다.

```bash
gpu-fetch INFER_JOB_ID --dest "$RUN/infer/result"
```

### 5. 100 epoch 추가 비교

`min40`과 `min80`은 3단계에서 `EPOCHS=100`으로 설정해 각각 학습합니다. 두 학습 모두 `weights/yolo26n.pt`에서 시작하며 결과는 각 실행 폴더의 `train/result/report.json`에서 확인합니다.

## Kaggle 제출

### CSV 검증

`infer/result/`에 저장된 제출 파일의 이름에서 데이터셋 / 모델 / 학습 기간 / Best epoch를 확인할 수 있습니다.

`pillbox4_yolo-rev-aihub-min80_yolo26n_e50_best-e048.csv`

아래 명령은 제출 횟수를 사용하지 않고 테스트 사진 842장의 예측과 약제 ID 및 박스 형식을 확인합니다.

```bash
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --csv "$RUN"/infer/result/*.csv --class-map "$RUN/infer/input/class_map.json"
```

<details>
<summary>실제 제출과 채점 상태 조회</summary>

[Kaggle 인증과 팀 확인](../../docs/setup.md#kaggle-submission)을 마친 뒤 `YOUR_KAGGLE_USERNAME`을 본인 사용자명으로 바꿉니다. **아래 명령은 제출 횟수를 1회 사용합니다.**

```bash
with_kaggle python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN" \
  --csv "$RUN"/infer/result/*.csv --class-map "$RUN/infer/input/class_map.json" \
  --purpose "YOLO26n / $DATASET / $EPOCHS epochs / Best" \
  --expected-account YOUR_KAGGLE_USERNAME --submit --wait-seconds 180
```

채점이 지연되면 같은 `--run-dir` / `--csv` / `--class-map`을 유지하고 `--purpose` 이하 옵션을 `--status`로 바꿔 조회합니다.

</details>
