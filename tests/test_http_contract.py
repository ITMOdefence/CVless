import io
import struct
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from server import MAX_JPEG_BYTES, create_app


class HttpContractTests(unittest.TestCase):
    def setUp(self):
        output = io.BytesIO()
        Image.new("RGB", (4, 3), "white").save(output, format="JPEG")
        self.jpeg = output.getvalue()
        self.results = [{"bbox_px": [0, 0, 4, 3], "score": None,
                         "position": {"range_m": 6.2, "azimuth_deg": 12.4,
                                      "method": "monocular_depth"}}]

        def estimate(image):
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (4, 3))
            return self.results

        self.client = TestClient(create_app(estimate))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def post(self, extra_headers=None, content=None):
        headers = {"Content-Type": "image/jpeg"}
        headers.update(extra_headers or {})
        return self.client.post("/v1/detect", content=self.jpeg if content is None else content,
                                headers=headers)

    def test_no_detector(self):
        with TestClient(create_app()) as client:
            response = client.post("/v1/detect", content=self.jpeg,
                                   headers={"Content-Type": "image/jpeg"})
            self.assertEqual(response.status_code, 501)
            with client.websocket_connect("/v1/detect/ws") as ws:
                ws.send_bytes(struct.pack("!Q", 42) + self.jpeg)
                self.assertEqual(ws.receive_json(), {
                    "frame_id": "42", "error": {"status": 501, "detail": response.json()["detail"]}
                })

    def test_request_without_frame_header_gets_generated_id(self):
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertRegex(body["frame_id"], r"^[0-9a-f]{32}$")
        self.assertEqual(body["persons"], self.results)

    def test_generated_id_is_different_for_each_request(self):
        first, second = self.post(), self.post()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertNotEqual(first.json()["frame_id"], second.json()["frame_id"])

    def test_explicit_frame_header_is_preserved(self):
        for frame_id in ("42", "camera-A/frame-42", "x" * 128):
            with self.subTest(frame_id=frame_id):
                response = self.post({"X-Frame-Id": frame_id})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {"frame_id": frame_id, "persons": self.results})

    def test_explicit_empty_frame_header_remains_invalid(self):
        response = self.post({"X-Frame-Id": ""})
        self.assertEqual(response.status_code, 400)
        self.assertIn("X-Frame-Id", response.json()["detail"])

    def test_explicit_overlong_frame_header_remains_invalid(self):
        response = self.post({"X-Frame-Id": "x" * 129})
        self.assertEqual(response.status_code, 400)
        self.assertIn("X-Frame-Id", response.json()["detail"])

    def test_wrong_content_type_remains_unsupported(self):
        response = self.post({"Content-Type": "application/octet-stream"})
        self.assertEqual(response.status_code, 415)

    def test_invalid_jpeg_without_frame_header_reports_image_error(self):
        response = self.post(content=b"not a JPEG")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid JPEG")
        self.assertEqual(self.post().status_code, 200)  # The inference lock was released.

    def test_byte_limit_applies_without_frame_header(self):
        response = self.post(content=b"x" * (MAX_JPEG_BYTES + 1))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["detail"], "JPEG exceeds the byte limit")

    def test_websocket_still_uses_its_binary_frame_id(self):
        with self.client.websocket_connect("/v1/detect/ws") as websocket:
            for frame_id in (42, 43):
                websocket.send_bytes(struct.pack("!Q", frame_id) + self.jpeg)
                self.assertEqual(websocket.receive_json(),
                                 {"frame_id": str(frame_id), "persons": self.results})


if __name__ == "__main__":
    unittest.main()
