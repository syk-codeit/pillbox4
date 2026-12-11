# PillBox4 데모

스마트폰 또는 PC에서 사진 한 장을 올리면 YOLO26n Run 37이 낱알의 위치와 약제 후보를 표시합니다. 밝은 배경에 낱알 1~4개를 겹치지 않게 놓은 사진을 권장합니다. 모델 점수는 예측에 대한 참고값입니다. 복용 판단에는 사용하지 마세요.

## 실행

Run 37의 선택 가중치인 `selected.pt`와 동일 실험의 `dataset-18/class_map.json`을 한 디렉터리에 둡니다. 앱이 시작할 때 두 파일의 SHA-256과 모델 클래스 순서를 검사합니다.

```bash
cd demo
PILLBOX4_MODEL_DIR=/absolute/path/to/run-37-model-files
docker build -t pillbox4-demo .
docker run -d --name pillbox4-demo --read-only --tmpfs /tmp:rw,size=192m,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --restart unless-stopped \
  -p 127.0.0.1:18878:8080 \
  --mount "type=bind,source=${PILLBOX4_MODEL_DIR},target=/models,readonly" \
  pillbox4-demo
```

로컬 포트에서 `/healthz`가 200을 반환하면 `/codeit-ai-engineer/projects/ai16-pill-detection/pillbox4-demo`를 엽니다. 운영에서는 Tailscale 내부 프록시에 화면의 정확한 경로와 그 하위 경로를 전달합니다. 프록시를 통과할 때 URL 접두사를 보존해야 합니다. 공개 프로젝트 게이트웨이에는 이 경로를 추가하지 않습니다.

## 입력과 결과

- JPEG / PNG / WebP / HEIC·HEIF 정지 사진 한 장을 받습니다. 입력 상한은 15 MiB와 50메가픽셀입니다.
- Run 37과 같은 입력 크기 640 및 후보 점수 0.05를 사용합니다. 데모의 예비 표시 기준은 `PILLBOX4_DISPLAY_SCORE=0.20`과 `PILLBOX4_LABEL_SCORE=0.65`입니다. 이 기준은 새 휴대폰 사진에서 검증하기 전의 기본값입니다.
- 화면 기준을 통과한 후보에 번호를 붙입니다. 분류 점수가 약제 표시 기준보다 낮으면 약제 ID 없이 `확인 필요`를 보여줍니다. 학습에 없는 약제도 지원 약제로 잘못 예측할 수 있습니다.
- 업로드는 메모리에서 처리합니다. 결과에는 방향을 보정하고 메타데이터를 제거한 JPEG 미리보기와 정규화 좌표를 넣습니다.

## 검증

의존성을 설치한 뒤 `demo/`에서 실행합니다.

```bash
python -m pip install httpx==0.28.1
python -m unittest discover -s tests -v
node --check static/demo.js
```

운영 연결 전 실제 체크포인트의 기존 검증 이미지 비교와 새 스마트폰 촬영 사진 검증을 수행합니다. 장치에서 사진 촬영 / 앨범 선택 / 회전된 사진의 박스 위치 / 검출 없음 / 다시 분석을 확인합니다.
