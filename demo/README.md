# PillBox4 사진 분석 데모

스마트폰이나 PC에서 사진을 올리면 알약마다 번호와 신뢰도가 표시되고 박스를 선택하면 사진 속 알약과 예측한 약제의 기준 사진을 나란히 볼 수 있습니다. 밝은 배경에 알약 1~4개를 겹치지 않게 놓고 촬영하세요. 모델이 학습하지 않은 약제를 등록된 약제로 잘못 인식할 수 있으므로 결과를 복용 판단에 사용하지 마세요.

## 모델과 기준 사진 준비

데모는 `yolo-rev-aihub-min80`으로 YOLO26n을 50 epoch 학습한 뒤 내부 검증으로 선택한 **48 epoch의 Best 가중치**를 사용합니다. 가중치와 클래스 매핑은 저장소에 포함되지 않으므로 두 파일의 실제 위치에 맞게 `WEIGHTS`와 `CLASS_MAP`을 지정하세요.

[프로젝트 환경 설정](../README.md#installation)을 마친 뒤 모든 명령을 프로젝트 루트에서 실행하세요. 앱이 시작할 때 두 파일의 SHA-256과 약제 ID 순서를 검사하므로 다른 가중치를 사용하려면 검증 후 [모델 정보와 해시](inference.py)를 함께 갱신하세요.

```bash
DATA_ROOT="$HOME/data/pillbox4"
WEIGHTS="$DATA_ROOT/weights/pytorch/min80/e50/best.pt"
CLASS_MAP="$DATA_ROOT/datasets/yolo-rev-aihub-min80/class_map.json"
REFERENCES="$DATA_ROOT/demo-reference/min80-n-e50-best"
```

기준 사진이 아직 없으면 아래 명령을 실행하세요. min80 검증 사진 681장과 라벨을 확인해 약제별로 정답 박스의 짧은 변이 가장 긴 사진을 고른 뒤 박스 영역을 잘라냅니다.

```bash
python -m demo.prepare_references \
  --data-root "$DATA_ROOT" \
  --output "$REFERENCES"
```

기준 사진 118장은 원본 비율을 유지한 채 최대 320 × 320px 크기의 WebP 파일로 저장합니다. 파일명은 약제 ID로 정하고 원본 이미지 ID와 BBox 좌표는 `manifest.json`에 기록합니다.

```text
demo-reference/
└── min80-n-e50-best/
    ├── 1900.webp
    ├── 3351.webp
    ├── 3483.webp
    ├── ...
    ├── 53384.webp
    └── manifest.json
```

## CPU에서 실행

API 서버와 [공통 추론 코드](../pillbox4/predictor.py)를 포함한 Docker 이미지를 빌드한 뒤 컨테이너를 실행할 때 모델과 기준 사진을 읽기 전용으로 연결합니다.

```bash
docker build -f demo/Dockerfile -t pillbox4-demo:min80 .
docker run -d --name pillbox4-demo-min80 --read-only --tmpfs /tmp:rw,size=256m,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  -p 127.0.0.1:18878:8080 \
  --mount "type=bind,source=$WEIGHTS,target=/models/best.pt,readonly" \
  --mount "type=bind,source=$CLASS_MAP,target=/models/class_map.json,readonly" \
  --mount "type=bind,source=$REFERENCES,target=/references,readonly" \
  pillbox4-demo:min80
```

[준비 상태](http://127.0.0.1:18878/healthz)에서 `ready`가 `true`이면 [데모](http://127.0.0.1:18878/codeit-ai-engineer/projects/ai16-pill-detection/pillbox4-demo)를 엽니다. 내부 프록시에서는 데모와 하위 경로의 URL 접두사를 유지하고 공개 프로젝트 게이트웨이에는 이 경로를 추가하지 않습니다.

## 사진 처리와 표시 기준

데모는 [YOLO26n 검출 결과](../docs/models.md#검출-후처리)에 화면 표시와 약제 ID 반환 기준을 추가로 적용합니다.

JPEG / PNG / WebP / HEIC / HEIF 형식의 정지 사진 한 장을 업로드할 수 있으며 최대 용량은 15 MiB, 최대 해상도는 5천만 픽셀입니다. 서버는 사진을 메모리에서 처리한 뒤 방향을 보정하고 메타데이터를 제거한 미리보기를 반환합니다.

| 단계 | 기준 |
|---|---|
| 모델 추론 | [공통 설정](../configs/yolo26n.yaml)의 입력 크기 640과 신뢰도 5%를 적용합니다. |
| 박스 표시 | 신뢰도 20% 이상인 후보만 표시하며 기준을 충족하는 후보가 없으면 결과를 비워 둡니다. |
| 중복 제거 | 약제 ID에 관계없이 박스의 IoU가 0.85 이상이면 신뢰도가 더 높은 후보를 남깁니다. |
| 후보 비교 | 비교 화면에는 `candidate_category_id`를 사용하며 신뢰도가 65% 미만이면 API의 `category_id`는 비워 둡니다. |
| 확인 안내 | 반올림 전 신뢰도가 95% 미만이면 박스에 ‘확인 필요’를 표시합니다. |

박스 표시 기준(20%)과 API의 약제 ID 반환 기준(65%)은 각각 `PILLBOX4_DISPLAY_SCORE`와 `PILLBOX4_LABEL_SCORE`로 조정할 수 있습니다. 이 기본값이 다양한 스마트폰 촬영 환경에서도 적절한지는 추가 검증이 필요합니다.

## 테스트

별도의 Python 3.12 가상환경에 데모 의존성을 설치하고 모의 검출 결과로 단위 테스트를 실행합니다.

```bash
python -m pip install -r demo/requirements.txt httpx==0.28.1
python -m unittest discover -s demo/tests -v
node --check demo/static/demo.js
```

실제 모델을 연결한 뒤에는 사진 업로드 / 박스 위치 / 기준 사진 조회 / 검출 없음 / 다시 분석을 확인합니다.
