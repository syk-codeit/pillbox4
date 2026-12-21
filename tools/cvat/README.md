# PillBox4 라벨 검수 화면

PillBox4의 1차 검수 대상은 `review_cases.csv`의 이미지 14장입니다. 공식 Kaggle 이미지와 COCO JSON에서 작업 사본을 준비합니다.

## 서버에서 실행

저장소 루트는 `/home/wooks/projects/pillbox4`입니다. Compose 설정은 CVAT Community v2.84.0을 기준으로 작성했습니다.

```bash
docker compose -f tools/cvat/compose.yaml config --quiet
docker compose -f tools/cvat/compose.yaml up -d
python3 tools/cvat/prepare_review.py --data-root /home/wooks/data/pillbox4 --work tools/cvat/work
```

`prepare_review.py`는 `work/import/`에 검수용 이미지와 원본 라벨 목록을 만듭니다. 운영 작업이 이미 준비된 상태에서는 기존 작업 폴더를 보관하고 새 작업 경로를 지정합니다. 정상 좌표는 CVAT에 그대로 올리고 이미지 밖에 있는 좌표는 목록에 따로 기록합니다. 사진을 새로 그리거나 값을 추정하는 단계는 사용자 검수에서 진행합니다.

`provision_review.py`는 PillBox4 사용자로 인증할 수 있는 CVAT 토큰 파일을 받아 초기 작업을 만듭니다. 다시 실행할 때 기존 라벨을 비교하며 검수가 시작된 작업을 덮어쓰지 않습니다. 작업 준비가 끝난 뒤에는 준비에만 사용한 토큰을 폐기합니다. 운영 비밀번호와 토큰은 Git에 저장하지 않습니다.

## 사용자 접속

코드잇 프로젝트의 데이터 탭에서 **라벨 편집**을 엽니다. 계정은 Data Viewer에서 사용하는 `pillbox4`와 같은 비밀번호입니다. CVAT는 Data Viewer의 자격 증명 검증값을 읽기 전용으로 사용합니다. CVAT의 `pillbox4`는 일반 사용자입니다.

**변경 비교**는 원본 라벨과 CVAT 저장본을 비교합니다. 승인했던 이미지를 다시 수정하면 **미승인 변경 보기**에서 마지막 승인 이후의 차이를 확인할 수 있습니다.

**클래스 확인**은 파일명의 클래스별 개수와 CVAT 저장본을 대조하고 다른 클래스가 같은 좌표에 붙은 박스를 표시합니다. 같은 약 조합의 참고 사진을 원본 COCO 라벨과 함께 보여줍니다. 클래스 버튼을 눌러 해당 약을 강조하고 **선택 약 확대**로 각인과 모양을 확인할 수 있습니다. 저장 후 **변경 새로고침**을 누르면 표시를 다시 계산합니다.

CVAT에서 박스와 클래스를 편집하고 저장합니다. **라벨 편집** 페이지로 돌아와 저장본을 확인한 뒤 승인할 이미지를 선택합니다.

- **선택한 수정 승인**과 **일괄 승인**은 검증을 통과한 CVAT 저장본을 `yolo-revised/review/label-revision.json`에 기록합니다. 일괄 승인은 보류와 확인이 필요한 건을 제외합니다.
- **선택 보류**는 현재 CVAT 저장본의 승인을 미룹니다. CVAT에서 이미지를 다시 수정하면 검수 대기로 돌아옵니다.
- **수정본 확정**은 기준 `yolo/`와 승인 기록으로 `yolo-revised/`를 만듭니다. 기존 이미지의 YOLO 라벨을 교체하고 기준 분할에서 제외했던 승인 이미지는 Kaggle 원본에서 복원합니다. 복원 이미지는 같은 약 조합이 속한 분할에 넣습니다.
- 확정 검증을 통과하면 데이터셋을 한 번에 교체합니다. 이후 수정 승인 기록은 다음 확정까지 `review/`에 쌓입니다. `review/dataset-revision.json`에는 현재 데이터셋에 적용한 리비전과 이미지별 라벨 정보가 기록됩니다.

기존 검수 기록은 `yolo-revised/label-revision.json`에서도 읽습니다. 첫 데이터셋 확정 때 승인 기록을 `review/`로 옮깁니다. 검수와 데이터셋 확정 이력은 `label-revisions/`에 보관합니다. 서버의 `yolo/`와 `label-revisions/`는 CVAT가 사용하는 경로로 `archive/review/` 아래의 기준 데이터와 승인 기록에 연결됩니다.

**확장 수정본 확정**은 왼쪽 수정본을 확정할 때 사용한 검수 기록을 읽습니다. 기준 `yolo-extra/`의 이미지 출처와 분할 및 클래스 매핑을 사용해 `yolo-extra-revised/`를 생성합니다. 라벨은 확장 데이터셋의 클래스 번호로 변환합니다. 적용한 검수 기록의 ID는 `yolo-extra-revised/review/dataset-revision.json`에 보관합니다. 학습에 사용하는 [최종 데이터셋](../../exps/yolo26-sykim/README.md#데이터셋)은 `DATA_ROOT/datasets/`에서 관리하며 CVAT에서 수정본을 확정해도 이 폴더의 라벨은 자동으로 변경되지 않습니다.

## 경로 검증

Tailscale Serve는 `/codeit-ai-engineer/projects/ai16-pill-detection/cvat/`만 CVAT의 로컬 프록시로 연결합니다. 프록시는 고정된 CVAT 버전의 브라우저 라우터·API·정적 파일 경로를 해당 접두사에 맞춥니다. CVAT 버전을 바꿀 때는 `prefix.conf`의 변환 규칙과 로그인 → 작업 열기 → 저장 → 새로고침 흐름을 다시 확인합니다. 공개 코드잇 사이트에서는 이 링크를 주입하지 않습니다.
