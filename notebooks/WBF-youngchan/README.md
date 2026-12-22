# PillBox4 - WBF Ensemble

## 실험 목적

서로 다른 학습 데이터 및 모델 설정으로 학습된 YOLO 모델의 예측 결과를 Weighted Boxes Fusion(WBF)으로 결합하여 객체 검출 성능을 개선한다.

## 실험 결과

| 실험 | 구성 | Kaggle Public |
|---|---|---:|
| EXP05 | YOLO26n | 0.99022 |
| EXP08 | YOLO26s | 0.98874 |
| MIN80 | 팀원 YOLO26n | 0.99756 |
| EXP12 | EXP05 + EXP08 | 0.99408 |
| EXP13 | MIN80 + EXP05 + EXP08 | **0.99877** |

## EXP13 최종 설정

| 모델 | 입력 해상도 | WBF 가중치 |
|---|---:|---:|
| MIN80 | 640 | 3 |
| EXP05 | 640 | 1 |
| EXP08 | 800 | 1 |

- WBF IoU threshold: 0.55
- Confidence threshold: 0.05
- 이미지당 최대 검출 수: 4
- 전체 클래스: 118종
- 공통 검증 데이터: 597장
- 공통 검증 객체: 2,250개

공통 검증 데이터에서 양쪽 모델의 학습 이미지와 약제 조합이 중복되는 데이터를 제외하였다.

MIN80 단일 모델의 검증 mAP@0.75:0.95는 0.974883이며, 최종 앙상블은 0.977472를 기록하였다.

## 실행 환경

- Python 3.12.10
- PyTorch 2.11.0+cu128
- Ultralytics 8.4.230
- NVIDIA RTX 3050 Ti Laptop GPU

기본 프로젝트 실행 환경을 준비한 후 WBF 실험용 가상환경에 추가 의존성을 설치한다.

`pip install -r notebooks/WBF-youngchan/requirements.txt`

## 실행 방법

저장소 루트에서 `scripts/wbf_ensemble.py`를 실행한다.

필수 인자:

| 인자 | 설명 |
|---|---|
| --images | 추론 대상 이미지 폴더 |
| --class-map | EXP02 클래스 매핑 JSON |
| --min80 | MIN80 가중치 경로 |
| --exp05 | EXP05 가중치 경로 |
| --exp08 | EXP08 가중치 경로 |
| --output | 제출 CSV 저장 경로 |

실제 데이터 및 학습 가중치는 저장소에 포함하지 않는다.

## 재현성 확인

최신 main 브랜치를 기반으로 독립 실행 스크립트를 작성하고 기존 EXP13 제출 CSV와 비교하였다.

- 테스트 이미지: 842장
- 검출 객체: 3,233개
- 이미지 ID 및 약제 ID: 일치
- 바운딩 박스 최대 오차: 0.0
- Confidence 최대 오차: 0.0

기존 제출 결과와 동일한 예측 결과를 확인하였다.

## 파일 구성

- eda_12.ipynb: 기존 두 모델의 WBF 앙상블 실험 기록
- eda_13.ipynb: 공통 검증 데이터 구축 및 세 모델 앙상블 실험 기록
- requirements.txt: WBF 추가 의존성
- scripts/wbf_ensemble.py: 독립 실행 가능한 최종 앙상블 코드

노트북은 기존 실험 과정을 보존하기 위한 자료로, 이전 프로젝트 구조와 로컬 데이터 경로에 의존한다. 최종 추론 재현에는 독립 실행 스크립트를 사용한다.