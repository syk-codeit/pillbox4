import base64
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from pillbox4.dataset import DATASETS, configuration, digest, read_json
from pillbox4.predictor import infer, load_model, ranked_candidates

MODEL_VERSION = "YOLO26n / yolo-rev-aihub-min80 / epoch 48 of 50"
WEIGHTS_HASH = "17e10499dbaa50a11d400fef0985bb5aa25a327f2296ca4fb742bcbe8f54a59c"
INFERENCE = configuration()["inference"]
MAX_PIXELS = 50_000_000
DUPLICATE_IOU = 0.85
FORMATS = ("JPEG", "PNG", "WEBP", "HEIF")

register_heif_opener(thumbnails=False)


class InvalidImage(ValueError):
    pass


class ImageTooLarge(InvalidImage):
    pass


def load_image(content: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(content), formats=FORMATS) as photo:
            width, height = photo.size
            if width * height > MAX_PIXELS:
                raise ImageTooLarge("사진 해상도가 너무 높습니다.")
            if getattr(photo, "is_animated", False):
                raise InvalidImage("정지 사진 한 장을 선택해 주세요.")
            return ImageOps.exif_transpose(photo).convert("RGB")
    except Image.DecompressionBombError as error:
        raise ImageTooLarge("사진 해상도가 너무 높습니다.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, RuntimeError) as error:
        raise InvalidImage("사진을 열 수 없습니다. JPEG, PNG, WebP 또는 HEIC 사진을 선택해 주세요.") from error


def box_iou(first: list[float], second: list[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = (
        max(0.0, min(ax2, bx2) - max(ax1, bx1))
        * max(0.0, min(ay2, by2) - max(ay1, by1))
    )
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


class PillDetector:
    def __init__(self, weights: Path, class_map: Path, display_score: float, label_score: float):
        if not INFERENCE["conf"] <= display_score <= label_score <= 1.0:
            raise ValueError("Require model confidence <= display score <= label score <= 1.0")
        if digest(weights) != WEIGHTS_HASH:
            raise ValueError("Expected YOLO26n min80 Best checkpoint")
        if digest(class_map) != DATASETS["min80"]["sha256"]["class_map.json"]:
            raise ValueError("Expected the min80 class map")
        self.model, self.classes = load_model(weights, read_json(class_map))
        self.display_score = display_score
        self.label_score = label_score

    def warm_up(self) -> None:
        with Image.new("RGB", (INFERENCE["imgsz"],) * 2) as photo:
            self.predict(photo)

    def predict(self, photo: Image.Image) -> list[dict]:
        result, = infer(self.model, photo, INFERENCE, "cpu")
        width, height = photo.size
        candidates = ranked_candidates(result.boxes.data.cpu().tolist(), (height, width), self.classes)
        detections = []
        for item in candidates:
            score = item["score"]
            if score < self.display_score:
                break
            x, y, w, h = item["bbox"]
            bounds = [x / width, y / height, (x + w) / width, (y + h) / height]
            # Competing classes can produce near-identical boxes for the same pill.
            if any(box_iou(bounds, kept["box"]) >= DUPLICATE_IOU for kept in detections):
                continue
            candidate = item["category_id"]
            detections.append({
                "box": bounds,
                "category_id": candidate if score >= self.label_score else None,
                "candidate_category_id": candidate,
                "review_recommended": score < 0.95,
                "score": score,
            })
        detections.sort(key=lambda item: (item["box"][1], item["box"][0]))
        return [dict(item, number=number) for number, item in enumerate(detections, 1)]


def make_result(detector: PillDetector, content: bytes) -> dict:
    with load_image(content) as photo:
        detections = detector.predict(photo)
        photo.thumbnail((1600, 1600))
        output = BytesIO()
        photo.save(output, format="JPEG", quality=85)
        return {
            "model": MODEL_VERSION,
            "preview": {
                "data": base64.b64encode(output.getvalue()).decode("ascii"),
                "width": photo.width,
                "height": photo.height,
            },
            "detections": detections,
        }
