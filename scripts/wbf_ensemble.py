"""EXP-13: MIN80, EXP05, EXP08 Weighted Boxes Fusion."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion

# 프로젝트 내부 모듈 불러오기
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pillbox4.predictor import load_model, predict, select


# EXP-13 최종 실험 설정
MODEL_NAMES = ["MIN80", "EXP05", "EXP08"]
WEIGHTS = [3, 1, 1]

CONF = 0.05
FALLBACK_CONF = 0.000001
WBF_IOU = 0.55
MAX_PILLS = 4


# 이미지별 원본 크기 확인
def get_image_sizes(image_dir):
    sizes = {}

    for path in sorted(image_dir.glob("*.png")):
        with Image.open(path) as img:
            image_id = int(path.stem)

            if image_id in sizes:
                raise ValueError(f"Duplicate image ID: {image_id}")

            sizes[image_id] = img.size

    if not sizes:
        raise ValueError("No images found")

    return sizes


# Ultralytics 방식으로 EXP05, EXP08 추론
def predict_ultralytics(weights, image_dir, classes, imgsz):
    model = YOLO(str(weights))

    model_classes = [
        int(model.names[i]) for i in range(len(model.names))
    ]

    if model_classes != classes:
        raise ValueError("Model class mapping mismatch")

    results = model.predict(
        source=str(image_dir),
        stream=True,
        imgsz=imgsz,
        batch=4,
        device=0,
        conf=FALLBACK_CONF,
        max_det=20,
        verbose=False
    )

    config = {
        "conf": CONF,
        "max_pills": MAX_PILLS
    }

    rows = []
    processed = set()

    for result in results:
        image_id = int(Path(result.path).stem)

        if image_id in processed:
            raise ValueError(f"Duplicate prediction: {image_id}")

        processed.add(image_id)

        selected, _ = select(
            result.boxes.data.cpu().tolist(),
            result.orig_shape,
            classes,
            config
        )

        rows.extend(
            dict(image_id=image_id, **row)
            for row in selected
        )

    expected = {
        int(path.stem)
        for path in image_dir.glob("*.png")
    }

    if processed != expected:
        raise ValueError("Incomplete inference")

    return rows


# 팀원의 Native PyTorch MIN80 모델 추론
def predict_min80(weights, image_dir, classes):
    model, mapping = load_model(weights)

    if set(mapping) != set(classes):
        raise ValueError("MIN80 class mapping mismatch")

    config = {
        "imgsz": 640,
        "batch": 4,
        "conf": CONF,
        "fallback_conf": FALLBACK_CONF,
        "iou": 0.5,
        "max_det": 20,
        "max_pills": MAX_PILLS
    }

    rows, stats = predict(
        model,
        image_dir,
        mapping,
        config,
        device="cuda:0"
    )

    print(stats)

    return rows


# COCO 픽셀 좌표를 WBF 정규화 좌표로 변환
def to_wbf_bbox(bbox, width, height):
    x, y, w, h = bbox

    return [
        x / width,
        y / height,
        (x + w) / width,
        (y + h) / height
    ]


# 이미지 ID를 기준으로 예측 결과 그룹화
def group_predictions(rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["image_id"]].append(row)

    return grouped


# 세 모델의 예측을 WBF로 융합
def run_ensemble(predictions, sizes):
    grouped = {
        name: group_predictions(rows)
        for name, rows in predictions.items()
    }

    ensemble_rows = []

    for image_id, (width, height) in sizes.items():
        boxes_list = []
        scores_list = []
        labels_list = []

        for name in MODEL_NAMES:
            rows = grouped[name].get(image_id, [])

            boxes_list.append([
                to_wbf_bbox(row["bbox"], width, height)
                for row in rows
            ])

            scores_list.append([
                row["score"] for row in rows
            ])

            labels_list.append([
                row["category_id"] for row in rows
            ])

        # 모델별 가중치를 적용하여 예측 박스 결합
        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=WEIGHTS,
            iou_thr=WBF_IOU,
            skip_box_thr=0.0
        )

        candidates = []

        # WBF 좌표를 COCO 픽셀 좌표로 복원
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box

            candidates.append({
                "image_id": image_id,
                "category_id": int(label),
                "bbox": [
                    float(x1 * width),
                    float(y1 * height),
                    float((x2 - x1) * width),
                    float((y2 - y1) * height)
                ],
                "score": float(score)
            })

        # Confidence 기준으로 최대 4개 객체 선택
        candidates.sort(key=lambda row: -row["score"])

        selected = [
            row for row in candidates
            if row["score"] >= CONF
        ][:MAX_PILLS]

        ensemble_rows.extend(selected or candidates[:1])

    return sorted(
        ensemble_rows,
        key=lambda row: (row["image_id"], -row["score"])
    )


# Kaggle 제출 형식으로 CSV 저장
def save_csv(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "annotation_id", "image_id", "category_id",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"
        ])

        for number, row in enumerate(rows, 1):
            writer.writerow([
                number,
                row["image_id"],
                row["category_id"],
                *row["bbox"],
                row["score"]
            ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, required=True)
    parser.add_argument("--min80", type=Path, required=True)
    parser.add_argument("--exp05", type=Path, required=True)
    parser.add_argument("--exp08", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    if args.output.exists():
        raise FileExistsError(args.output)

    classes = json.loads(
        args.class_map.read_text(encoding="utf-8")
    )

    sizes = get_image_sizes(args.images)

    # 모델별 추론 실행 및 GPU 메모리 정리
    predictions = {}

    print("MIN80 inference...")
    predictions["MIN80"] = predict_min80(
        args.min80, args.images, classes
    )
    torch.cuda.empty_cache()

    print("EXP05 inference...")
    predictions["EXP05"] = predict_ultralytics(
        args.exp05, args.images, classes, 640
    )
    torch.cuda.empty_cache()

    print("EXP08 inference...")
    predictions["EXP08"] = predict_ultralytics(
        args.exp08, args.images, classes, 800
    )
    torch.cuda.empty_cache()

    # 최종 앙상블 실행
    rows = run_ensemble(predictions, sizes)

    detected_ids = {row["image_id"] for row in rows}

    if detected_ids != set(sizes):
        raise ValueError("Missing image predictions")

    if not all(row["category_id"] in classes for row in rows):
        raise ValueError("Unknown category ID")

    save_csv(rows, args.output)

    print("Images:", len(detected_ids))
    print("Detections:", len(rows))
    print("Output:", args.output)


if __name__ == "__main__":
    main()