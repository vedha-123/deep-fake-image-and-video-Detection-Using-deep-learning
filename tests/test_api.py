import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.main import create_app
from backend.routes import detection as detection_routes
from backend.services.video_policy import NoFacesDetectedError
from database.db import create_database_engine, get_db, initialize_database
from database.models import DetectionHistory, UserSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = PROJECT_ROOT / "sample_video.mp4"


def _find_project_image() -> Path | None:
    supported_extensions = {".jpg", ".jpeg", ".png"}
    for path in (PROJECT_ROOT / "dataset").rglob("*"):
        if path.is_file() and path.suffix.lower() in supported_extensions:
            return path
    return None


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "api-test.sqlite"
        database_url = f"sqlite:///{database_path.as_posix()}"
        self.engine = create_database_engine(database_url)
        initialize_database(self.engine)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )

        def override_get_db():
            with self.session_factory() as session:
                yield session

        self.app = create_app(database_initializer=lambda: None)
        self.app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(self.app, base_url="https://testserver")
        self.cookie_setting = patch.dict(
            os.environ,
            {"DEEPFAKE_AUTH_COOKIE_SECURE": "true"},
        )
        self.cookie_setting.start()
        registration = self.client.post(
            "/api/auth/register",
            json={
                "full_name": "API Test User",
                "email": "api-test@example.com",
                "username": "api_test_user",
                "password": "a-reasonable-long-password",
            },
        )
        if registration.status_code != 201:
            self.fail(f"Test account registration failed: {registration.text}")
        self.user_id = registration.json()["id"]
        login = self.client.post(
            "/api/auth/login",
            json={
                "identifier": "api_test_user",
                "password": "a-reasonable-long-password",
            },
        )
        if login.status_code != 200:
            self.fail(f"Test account login failed: {login.text}")

    def tearDown(self):
        self.client.close()
        self.cookie_setting.stop()
        self.engine.dispose()
        self.temporary_directory.cleanup()

    def test_health_endpoint_checks_database(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "database": "ok"})

    def test_protected_data_endpoints_reject_anonymous_requests(self):
        with TestClient(self.app, base_url="https://testserver") as anonymous_client:
            self.assertEqual(anonymous_client.get("/api/history").status_code, 401)
            self.assertEqual(
                anonymous_client.get("/api/history/1").status_code,
                401,
            )
            self.assertEqual(
                anonymous_client.delete("/api/history/1").status_code,
                401,
            )
            self.assertEqual(anonymous_client.get("/api/metrics").status_code, 401)
            self.assertEqual(anonymous_client.get("/api/models").status_code, 401)
            self.assertEqual(
                anonymous_client.post(
                    "/api/detect/image",
                    files={"file": ("sample.txt", b"no access", "text/plain")},
                ).status_code,
                401,
            )

    def test_logout_blocks_subsequent_protected_api_requests(self):
        logout = self.client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 204)
        self.assertEqual(self.client.get("/api/history").status_code, 401)
        self.assertEqual(self.client.get("/api/metrics").status_code, 401)
        with self.session_factory() as session:
            saved_session = session.scalar(select(UserSession))
            self.assertIsNotNone(saved_session.revoked_at)

    def test_history_record_ids_are_scoped_to_the_authenticated_owner(self):
        with self.session_factory() as session:
            record = DetectionHistory(
                user_id=self.user_id,
                filename="owner-only.jpg",
                detection_type="IMAGE",
                predicted_class="REAL",
                prediction_score=0.81,
                model_name="MobileNetV2",
                processing_time=0.25,
                status="SUCCESS",
            )
            legacy_record = DetectionHistory(
                filename="legacy-unassigned.jpg",
                detection_type="IMAGE",
                predicted_class="REAL",
                prediction_score=0.72,
                model_name="MobileNetV2",
                processing_time=0.5,
                status="SUCCESS",
            )
            session.add_all([record, legacy_record])
            session.commit()
            record_id = record.id
            legacy_record_id = legacy_record.id

        own_history = self.client.get("/api/history")
        self.assertEqual(own_history.status_code, 200)
        self.assertEqual(own_history.json()["total"], 1)
        self.assertNotIn(
            legacy_record_id,
            {item["id"] for item in own_history.json()["items"]},
        )

        with TestClient(self.app, base_url="https://testserver") as other_client:
            registration = other_client.post(
                "/api/auth/register",
                json={
                    "full_name": "Other User",
                    "email": "other-user@example.com",
                    "username": "other_user",
                    "password": "a-reasonable-long-password",
                },
            )
            self.assertEqual(registration.status_code, 201)
            login = other_client.post(
                "/api/auth/login",
                json={
                    "identifier": "other_user",
                    "password": "a-reasonable-long-password",
                },
            )
            self.assertEqual(login.status_code, 200)

            other_history = other_client.get("/api/history")
            self.assertEqual(other_history.status_code, 200)
            self.assertEqual(other_history.json()["total"], 0)
            self.assertEqual(
                other_client.get(f"/api/history/{record_id}").status_code,
                404,
            )
            self.assertEqual(
                other_client.delete(f"/api/history/{record_id}").status_code,
                404,
            )

        with self.session_factory() as session:
            self.assertIsNotNone(session.get(DetectionHistory, record_id))
            self.assertIsNotNone(session.get(DetectionHistory, legacy_record_id))

    def test_idempotency_retry_cannot_return_another_users_detection(self):
        request_id = str(uuid4())
        with self.session_factory() as session:
            session.add(
                DetectionHistory(
                    user_id=self.user_id,
                    filename="private.jpg",
                    detection_type="IMAGE",
                    predicted_class="FAKE",
                    prediction_score=0.93,
                    model_name="MobileNetV2",
                    processing_time=0.3,
                    status="SUCCESS",
                    request_id=request_id,
                )
            )
            session.commit()

        with TestClient(self.app, base_url="https://testserver") as other_client:
            registration = other_client.post(
                "/api/auth/register",
                json={
                    "full_name": "Retry User",
                    "email": "retry-user@example.com",
                    "username": "retry_user",
                    "password": "a-reasonable-long-password",
                },
            )
            self.assertEqual(registration.status_code, 201)
            login = other_client.post(
                "/api/auth/login",
                json={
                    "identifier": "retry_user",
                    "password": "a-reasonable-long-password",
                },
            )
            self.assertEqual(login.status_code, 200)

            image_bytes = BytesIO()
            Image.new("RGB", (4, 4), color="blue").save(
                image_bytes,
                format="JPEG",
            )
            with patch.object(
                detection_routes.detection_service,
                "detect_image",
                return_value={
                    "detection_type": "IMAGE",
                    "predicted_class": "REAL",
                    "prediction_score": 0.9,
                    "model_name": "MobileNetV2",
                    "processing_time": 0.1,
                },
            ):
                response = other_client.post(
                    "/api/detect/image",
                    files={
                        "file": (
                            "retry.jpg",
                            image_bytes.getvalue(),
                            "image/jpeg",
                        )
                    },
                    headers={"Idempotency-Key": request_id},
                )

        self.assertEqual(response.status_code, 409)
        self.assertNotIn("private.jpg", response.text)

    def test_unsupported_upload_type_is_rejected(self):
        response = self.client.post(
            "/api/detect/image",
            files={"file": ("sample.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)
        self.assertIn("detail", response.json())

    def test_invalid_image_content_is_rejected(self):
        response = self.client.post(
            "/api/detect/image",
            files={"file": ("sample.jpg", b"not an image", "image/jpeg")},
        )
        self.assertEqual(response.status_code, 422)

    def test_configured_upload_limits_and_oversize_rejection(self):
        self.assertEqual(detection_routes.MAX_IMAGE_BYTES, 25 * 1024 * 1024)
        self.assertEqual(detection_routes.MAX_VIDEO_BYTES, 200 * 1024 * 1024)
        with patch.object(detection_routes, "MAX_IMAGE_BYTES", 4):
            image_response = self.client.post(
                "/api/detect/image",
                files={"file": ("sample.jpg", b"12345", "image/jpeg")},
            )
        self.assertEqual(image_response.status_code, 413)

        with patch.object(detection_routes, "MAX_VIDEO_BYTES", 4):
            video_response = self.client.post(
                "/api/detect/video",
                files={"file": ("sample.mp4", b"12345", "video/mp4")},
            )
        self.assertEqual(video_response.status_code, 413)

    def test_real_image_model_result_is_persisted_and_history_is_manageable(self):
        image_path = _find_project_image()
        if image_path is None:
            self.skipTest("No existing project image is available for model inference.")
        image_bytes = image_path.read_bytes()
        request_id = str(uuid4())
        content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        upload = {
            "file": (image_path.name, image_bytes, content_type),
        }

        response = self.client.post(
            "/api/detect/image",
            files=upload,
            headers={"Idempotency-Key": request_id},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["predicted_class"], {"REAL", "FAKE"})
        self.assertGreaterEqual(result["prediction_score"], 0.0)
        self.assertLessEqual(result["prediction_score"], 1.0)
        self.assertEqual(result["model_name"], "MobileNetV2")
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["request_id"], request_id)
        self.assertIsNotNone(result["explanation"])
        self.assertGreater(result["processing_time"], 0)
        with self.session_factory() as session:
            saved_record = session.get(DetectionHistory, result["id"])
            self.assertEqual(saved_record.user_id, self.user_id)

        retry = self.client.post(
            "/api/detect/image",
            files=upload,
            headers={"Idempotency-Key": request_id},
        )
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertEqual(retry.json()["id"], result["id"])

        history = self.client.get(
            "/api/history",
            params={
                "detection_type": "IMAGE",
                "predicted_class": result["predicted_class"],
                "filename": image_path.name,
            },
        )
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(history.json()["total"], 1)
        self.assertEqual(history.json()["items"][0]["id"], result["id"])

        record = self.client.get(f"/api/history/{result['id']}")
        self.assertEqual(record.status_code, 200)
        self.assertEqual(record.json()["filename"], image_path.name)

        deleted = self.client.delete(f"/api/history/{result['id']}")
        self.assertEqual(deleted.status_code, 204)
        missing_record = self.client.get(f"/api/history/{result['id']}")
        self.assertEqual(missing_record.status_code, 404)

    def test_real_video_pipeline_result_is_persisted_and_temp_file_is_cleaned(self):
        if not SAMPLE_VIDEO.is_file():
            self.skipTest("The project's existing sample video is unavailable.")
        existing_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        response = self.client.post(
            "/api/detect/video",
            files={
                "file": (
                    SAMPLE_VIDEO.name,
                    SAMPLE_VIDEO.read_bytes(),
                    "video/mp4",
                )
            },
            headers={"Idempotency-Key": str(uuid4())},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["predicted_class"], {"REAL", "FAKE"})
        self.assertGreaterEqual(result["prediction_score"], 0.0)
        self.assertLessEqual(result["prediction_score"], 1.0)
        self.assertGreater(result["face_detections"], 0)
        self.assertEqual(result["model_name"], "Custom CNN (video)")
        self.assertEqual(result["status"], "SUCCESS")
        self.assertIsNone(result["average_change"])

        remaining_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        self.assertEqual(remaining_temp_dirs, existing_temp_dirs)

    def test_video_without_detectable_faces_returns_actionable_error_and_cleans_temp(self):
        if not SAMPLE_VIDEO.is_file():
            self.skipTest("The project's existing sample video is unavailable.")
        existing_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        with patch.object(
            detection_routes.detection_service,
            "detect_video",
            side_effect=NoFacesDetectedError(
                "No detectable faces were found in this video."
            ),
        ):
            response = self.client.post(
                "/api/detect/video",
                files={
                    "file": (
                        SAMPLE_VIDEO.name,
                        SAMPLE_VIDEO.read_bytes(),
                        "video/mp4",
                    )
                },
                headers={"Idempotency-Key": str(uuid4())},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("No detectable faces", response.json()["detail"])
        remaining_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        self.assertEqual(remaining_temp_dirs, existing_temp_dirs)

    def test_video_decode_failure_returns_clear_error_and_cleans_temp(self):
        class FailedDecodeCapture:
            released = False

            def isOpened(self):
                return True

            def get(self, property_id):
                values = {
                    detection_routes.cv2.CAP_PROP_FPS: 30.0,
                    detection_routes.cv2.CAP_PROP_FRAME_COUNT: 20.0,
                    detection_routes.cv2.CAP_PROP_FRAME_WIDTH: 320.0,
                    detection_routes.cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
                }
                return values.get(property_id, 0.0)

            def read(self):
                return False, None

            def release(self):
                self.released = True

        capture = FailedDecodeCapture()
        existing_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        with patch.object(
            detection_routes.cv2,
            "VideoCapture",
            return_value=capture,
        ):
            response = self.client.post(
                "/api/detect/video",
                files={"file": ("unreadable.mp4", b"not a video", "video/mp4")},
                headers={"Idempotency-Key": str(uuid4())},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("no readable frames", response.json()["detail"].lower())
        self.assertTrue(capture.released)
        remaining_temp_dirs = {
            path.name
            for path in Path(tempfile.gettempdir()).glob("deepfake-upload-*")
        }
        self.assertEqual(remaining_temp_dirs, existing_temp_dirs)

    def test_video_processing_limit_rejects_excess_concurrency(self):
        from threading import BoundedSemaphore

        semaphore = BoundedSemaphore(1)
        self.assertTrue(semaphore.acquire(blocking=False))
        try:
            with patch.object(
                detection_routes,
                "VIDEO_PROCESSING_SEMAPHORE",
                semaphore,
            ):
                response = self.client.post(
                    "/api/detect/video",
                    files={"file": ("busy.mp4", b"payload", "video/mp4")},
                )
        finally:
            semaphore.release()

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "1")

    def test_missing_image_model_returns_service_error_and_failed_history(self):
        image_path = _find_project_image()
        if image_path is None:
            self.skipTest("No existing project image is available for validation.")
        request_id = str(uuid4())
        with patch.dict(
            os.environ,
            {"DEEPFAKE_MOBILENETV2_MODEL": str(Path(self.temporary_directory.name) / "missing.keras")},
        ):
            response = self.client.post(
                "/api/detect/image",
                files={
                    "file": (
                        image_path.name,
                        image_path.read_bytes(),
                        "image/png"
                        if image_path.suffix.lower() == ".png"
                        else "image/jpeg",
                    )
                },
                headers={"Idempotency-Key": request_id},
            )
        self.assertEqual(response.status_code, 503)

        with self.session_factory() as session:
            record = session.query(DetectionHistory).filter_by(
                request_id=request_id
            ).one()
            self.assertEqual(record.user_id, self.user_id)
            self.assertEqual(record.status, "FAILED")
            self.assertIsNone(record.predicted_class)
            self.assertIsNone(record.prediction_score)

    def test_metrics_and_models_endpoints_return_only_available_information(self):
        metrics = self.client.get("/api/metrics")
        self.assertEqual(metrics.status_code, 200)
        self.assertEqual(metrics.json(), {"items": [], "total": 0})

        models = self.client.get("/api/models")
        self.assertEqual(models.status_code, 200)
        self.assertEqual(
            {model["task"] for model in models.json()},
            {"IMAGE", "VIDEO"},
        )
        self.assertTrue(all("path" not in model for model in models.json()))


if __name__ == "__main__":
    unittest.main()
