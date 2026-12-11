import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

MODEL_VERSION = "YOLO26n / Run 37 / epoch 80"
WEIGHTS_HASH = "3315da85c3a91e93aa342de15267dd38edf22cff68b460c42ea84f1724121f5b"
MAPPING_HASH = "b16ceb813b04e2da2d8fb713db47aeeeaae698147084d83380365afb231679ce"
MAX_PIXELS = 50_000_000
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


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PillDetector:
    def __init__(self, weights: Path, class_map: Path, display_score: float, label_score: float):
        if not 0.05 <= display_score <= label_score <= 1.0:
            raise ValueError("Require 0.05 <= display score <= label score <= 1.0")
        if sha256_file(weights) != WEIGHTS_HASH or sha256_file(class_map) != MAPPING_HASH:
            raise ValueError("Run 37 checkpoint or class map checksum mismatch")
        self.classes = json.loads(class_map.read_text(encoding="utf-8"))
        if (len(self.classes) != 118 or len(set(self.classes)) != 118
                or any(type(category) is not int or category <= 0 for category in self.classes)):
            raise ValueError("Unexpected Run 37 class map")
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        if self.model.names != {index: str(category) for index, category in enumerate(self.classes)}:
            raise ValueError("Model and class map disagree")
        self.display_score = display_score
        self.label_score = label_score

    def warm_up(self) -> None:
        with Image.new("RGB", (640, 640)) as photo:
            self.predict(photo)

    def predict(self, photo: Image.Image) -> list[dict]:
        result = self.model.predict(photo, imgsz=640, conf=0.05, device="cpu", verbose=False)[0]
        detections = []
        for box in result.boxes.data.cpu().tolist():
            x1, y1, x2, y2, score, index = box
            if score < self.display_score:
                continue
            width, height = photo.size
            bounds = [max(0.0, min(1.0, value)) for value in (x1 / width, y1 / height, x2 / width, y2 / height)]
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                continue
            detections.append({
                "box": bounds,
                "category_id": self.classes[int(index)] if score >= self.label_score else None,
                "score": round(score, 3),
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
