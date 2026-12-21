import base64
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image

from demo.app import PREFIX, create_app
from demo.inference import PillDetector


class ProbeDetector:
    def predict(self, photo):
        if photo.getpixel((0, 0)) == (0, 0, 0):
            return []
        return [{
            "number": 1, "box": [0.1, 0.2, 0.6, 0.7], "category_id": 20238,
            "candidate_category_id": 20238, "review_recommended": True, "score": 0.9,
        }]


def sample(image_format, color, orientation=1):
    photo = Image.new("RGB", (40, 20), color)
    stream = BytesIO()
    exif = photo.getexif()
    exif[274] = orientation
    photo.save(stream, format=image_format, exif=exif)
    return stream.getvalue()


class DemoTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        (directory / "manifest.json").write_text(json.dumps({"20238": {"image_id": 835}}))
        (directory / "20238.webp").write_bytes(sample("WEBP", "white"))
        self.client = self.enterContext(TestClient(create_app(ProbeDetector, directory)))
        self.predict_url = PREFIX + "/api/predict"

    def test_page_and_static_file_paths(self):
        page = self.client.get(PREFIX)
        self.assertEqual(page.status_code, 200)
        self.assertIn(PREFIX + "/static/demo.js", page.text)
        self.assertEqual(self.client.get(PREFIX + "/static/demo.js").status_code, 200)
        self.assertEqual(self.client.get(PREFIX + "/", follow_redirects=False).headers["location"], PREFIX)

    def test_rotated_photo_and_box_share_coordinate_frame(self):
        response = self.client.post(self.predict_url, files={"photo": ("phone.jpg", sample("JPEG", "white", 6))})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        result = response.json()
        self.assertEqual(result["detections"][0]["category_id"], 20238)
        self.assertTrue(result["detections"][0]["reference_available"])
        self.assertEqual(result["detections"][0]["box"], [0.1, 0.2, 0.6, 0.7])
        preview = result["preview"]
        self.assertEqual((preview["width"], preview["height"]), (20, 40))
        with Image.open(BytesIO(base64.b64decode(preview["data"]))) as image:
            self.assertEqual(image.size, (20, 40))
            self.assertFalse(image.getexif())

    def test_heic_photo_and_empty_result(self):
        response = self.client.post(self.predict_url, files={"photo": ("phone.heic", sample("HEIF", "black"))})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["detections"], [])

    def test_invalid_and_multiple_files(self):
        invalid = self.client.post(self.predict_url, files={"photo": ("fake.jpg", b"not a photo")})
        self.assertEqual(invalid.status_code, 415)
        many = self.client.post(self.predict_url, files=[("photo", ("a.png", b"a")), ("photo", ("b.png", b"b"))])
        self.assertEqual(many.status_code, 400)

    def test_oversize_rejected(self):
        payload = bytes(16 * 1024 * 1024)
        response = self.client.post(self.predict_url, files={"photo": ("large.jpg", payload)})
        self.assertEqual(response.status_code, 413)

    def test_registered_reference_image(self):
        url = PREFIX + "/references/"
        response = self.client.get(url + "20238")
        self.assertEqual(response.headers["content-type"], "image/webp")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get(url + "28763").status_code, 404)

    def detect(self, boxes, classes=(28763,)):
        tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: boxes))
        detector = PillDetector.__new__(PillDetector)
        detector.model = Mock()
        detector.model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=tensor))]
        detector.classes = classes
        detector.display_score = 0.20
        detector.label_score = 0.65
        with Image.new("RGB", (40, 40)) as photo:
            result = detector.predict(photo)
        self.assertEqual(detector.model.predict.call_args.kwargs["conf"], 0.05)
        return result

    def test_no_forced_detection(self):
        for score in (0.01, 0.05, 0.1999):
            self.assertEqual(self.detect([[0, 0, 10, 10, score, 0]]), [])
        self.assertEqual(self.detect([]), [])

    def test_display_and_label_boundaries(self):
        result = self.detect([[0, 0, 10, 10, 0.20, 0], [20, 20, 40, 40, 0.65, 0]])
        self.assertEqual([d["category_id"] for d in result], [None, 28763])
        self.assertEqual(result[1]["box"], [0.5, 0.5, 1.0, 1.0])

    def test_wrong_weights_are_rejected(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "wrong.pt"
        path.write_bytes(b"wrong weights")
        with self.assertRaisesRegex(ValueError, "min80"):
            PillDetector(path, path.with_name("class_map.json"), 0.20, 0.65)

    def test_overlapping_classes_keep_the_highest_score_and_renumber(self):
        boxes = [
            [0, 0, 10, 10, 0.92, 0],
            [10, 20, 30, 38, 0.61, 0],
            [11, 20, 31, 38, 0.64, 1],
            [15, 20, 35, 38, 0.55, 0],
        ]
        result = self.detect(boxes, (43233, 20004))
        self.assertEqual([box["number"] for box in result], [1, 2, 3])
        self.assertEqual([box["score"] for box in result], [0.92, 0.64, 0.55])
        self.assertEqual(result[1]["candidate_category_id"], 20004)
        self.assertTrue(result[1]["review_recommended"])

    def test_recommendation_uses_unrounded_score(self):
        boxes = [
            [0, 0, 10, 10, 0.9499, 0],
            [0, 11, 10, 21, 0.95, 0],
            [0, 22, 10, 32, 0.50, 0],
        ]
        result = self.detect(boxes)
        self.assertEqual([box["review_recommended"] for box in result], [True, False, True])
        self.assertIsNone(result[2]["category_id"])
        self.assertEqual(result[2]["candidate_category_id"], 28763)


if __name__ == "__main__":
    unittest.main()
