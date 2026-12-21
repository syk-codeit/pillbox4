# PillBox4

사진 속 경구약제의 종류와 위치를 검출하는 코드잇 AI 16기 4팀 프로젝트입니다. 공식 데이터를 준비하고 COCO 라벨을 점검한 뒤 임시 제출 CSV를 검증하거나 YOLO26으로 공식 테스트 이미지의 예측을 생성할 수 있습니다.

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

### Generate a Submission CSV

위에서 만든 실행 폴더에 임시 제출용 CSV를 생성하고 형식을 검증합니다.

```bash
python scripts/generate_dummy_submission.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
python scripts/submit_to_kaggle.py --data-root "$DATA_ROOT" --run-dir "$RUN_DIR"
```

실제 업로드와 채점 조회는 [Kaggle 제출 절차](docs/setup.md#kaggle-submission)를 따릅니다.

### YOLO26n 약제 검출

[YOLO26n 실험 가이드](exps/yolo26-sykim/README.md)에서 공식 사진과 AI Hub 사진으로 구성한 여섯 데이터셋의 학습 조건과 결과를 확인할 수 있습니다. 데이터셋별로 50 epoch씩 학습하고 min40과 min80은 100 epoch도 비교합니다. 전체 내부 검증에서 선택한 Best 가중치로 공식 테스트 사진 842장을 추론합니다.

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
├── weights/yolo26n.pt           # 사전 학습 가중치
├── runs/                        # 새 학습과 추론 결과
├── kaggle/                      # 공식 ZIP과 압축 해제본
├── aihub/                       # AI Hub 원본 자료
└── archive/                     # 이전 데이터셋과 검수 및 실험 기록
```

`prepare_dataset.py`는 공식 원본과 `datasets/test/images/`를 준비합니다. 학습에 사용하는 [검수된 데이터셋 6개](exps/yolo26-sykim/README.md#데이터셋)와 사전 학습 가중치는 별도로 준비합니다. 학습과 제출에 `archive/`는 필요하지 않습니다.

## Repository Structure

```text
pillbox4/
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
│   └── dataset.py                    # 스크립트가 공유하는 데이터 읽기 로직
├── Dockerfile                        # Docker 실행 이미지 정의
└── requirements.txt                 # Python 패키지 목록
```

데이터 점검 코드는 `scripts/inspect_dataset.py`에서 시작할 수 있고 VS Code Colab에서는 `notebooks/pillbox4_quickstart.ipynb`를 엽니다.

## Documentation

- [실행 가이드](docs/setup.md) — Kaggle 인증 / Windows venv / Docker / VS Code Colab / 제출 및 채점 조회
- [Kaggle 대회](https://www.kaggle.com/competitions/ai-16-object-detection/overview)
- [Kaggle 데이터 안내](https://www.kaggle.com/competitions/ai-16-object-detection/data)
- [Kaggle 평가지표 및 제출 형식](https://www.kaggle.com/competitions/ai-16-object-detection/overview/evaluation)
- [코드잇 초급 프로젝트 가이드](https://codeit.notion.site/AI-1b36fd228e8d80bd9f6dc99b409f952c)

팀 논의와 작업 기록은 [PillBox4 팀 작업 문서](https://docs.google.com/document/d/1cWXk9ELa3ri1N6nqGt3_7bECJ93PyhhcPHLe0e6VRwc/edit)에 정리하고 코드 변경은 `main`을 대상으로 PR을 열어 검토받습니다.
