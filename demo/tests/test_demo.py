import base64
import unittest
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app import PREFIX, create_app


class ProbeDetector:
    def predict(self, photo):
        if photo.getpixel((0, 0)) == (0, 0, 0):
            return []
        return [{"number": 1, "box": [0.1, 0.2, 0.6, 0.7], "category_id": 20238, "score": 0.9}]


def sample(image_format, color, orientation=1):
    photo = Image.new("RGB", (40, 20), color)
    stream = BytesIO()
    exif = photo.getexif()
    exif[274] = orientation
    photo.save(stream, format=image_format, exif=exif)
    return stream.getvalue()


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(create_app(ProbeDetector)))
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


if __name__ == "__main__":
    unittest.main()
