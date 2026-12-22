import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from backend.main import create_app
from database.db import create_database_engine, get_db, initialize_database


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


def _find_project_image() -> Path | None:
    for path in (PROJECT_ROOT / "dataset").rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return path
    return None


class FrontendIntegrationTests(unittest.TestCase):
    def test_image_and_video_pages_use_real_api_results(self):
        image_path = _find_project_image()
        video_path = PROJECT_ROOT / "sample_video.mp4"
        if image_path is None:
            self.skipTest("No existing project image is available for model inference.")
        if not video_path.is_file():
            self.skipTest("The project's existing sample video is unavailable.")

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "frontend-test.sqlite"
            engine = create_database_engine(
                f"sqlite:///{database_path.as_posix()}"
            )
            initialize_database(engine)
            session_factory = sessionmaker(
                bind=engine,
                autoflush=False,
                expire_on_commit=False,
            )

            def override_get_db():
                with session_factory() as session:
                    yield session

            api_app = create_app(database_initializer=lambda: None)
            api_app.dependency_overrides[get_db] = override_get_db

            try:
                with TestClient(
                    api_app,
                    base_url="https://testserver",
                ) as api_test_client:
                    def forward_request(method, url, **kwargs):
                        kwargs.pop("timeout", None)
                        response = api_test_client.request(
                            method,
                            urlsplit(url).path,
                            **kwargs,
                        )
                        response.ok = response.is_success
                        return response

                    with patch.dict(
                        os.environ,
                        {
                            "DEEPFAKE_API_URL": "http://127.0.0.1:8000",
                            "DEEPFAKE_AUTH_COOKIE_SECURE": "true",
                        },
                    ), patch(
                        "requests.Session.request",
                        side_effect=forward_request,
                    ):
                        registration = api_test_client.post(
                            "/api/auth/register",
                            json={
                                "full_name": "Frontend Test User",
                                "email": "frontend-test@example.com",
                                "username": "frontend_test",
                                "password": "a-reasonable-long-password",
                            },
                        )
                        self.assertEqual(registration.status_code, 201)
                        from components import pages

                        pages._load_analysis_counts.clear()
                        pages._load_history_page.clear()
                        pages._load_metrics.clear()
                        pages._load_models.clear()
                        app = AppTest.from_file(
                            str(APP_PATH),
                            default_timeout=120,
                        ).run()
                        app.text_input(key="auth_login_identifier").set_value(
                            "frontend_test"
                        )
                        app.text_input(key="auth_login_password").set_value(
                            "a-reasonable-long-password"
                        )
                        app.button(key="auth_login_submit").click().run()
                        self.assertFalse(app.exception, app.exception)
                        app.radio(key="project_navigation").set_value(
                            "Image Detection"
                        ).run()
                        app.file_uploader(key="image_upload_0").upload(
                            image_path.name,
                            image_path.read_bytes(),
                        ).run()
                        app.button(key="analyze_image").click().run()
                        self.assertFalse(app.exception, app.exception)
                        self.assertTrue(
                            any(
                                "AI Explainability" in element.value
                                for element in app.markdown
                            )
                        )

                        app.radio(key="project_navigation").set_value(
                            "Video Detection"
                        ).run()
                        app.file_uploader(key="video_upload_0").upload(
                            video_path.name,
                            video_path.read_bytes(),
                        ).run()
                        app.button(key="analyze_video").click().run()
                        self.assertFalse(app.exception, app.exception)
                        self.assertTrue(
                            any(
                                "Clip-level signals" in element.value
                                for element in app.markdown
                            )
                        )
                        app.radio(key="project_navigation").set_value(
                            "Model Performance"
                        ).run()
                        self.assertFalse(app.exception, app.exception)
                        self.assertTrue(
                            any(
                                "Independent source-disjoint test results are not yet available. "
                                "Current model performance should be interpreted as exploratory "
                                "validation or diagnostic results."
                                in element.value
                                for element in app.info
                            )
                        )
                        self.assertTrue(
                            any(
                                "No traceable image detection evaluation data"
                                in element.value
                                for element in app.info
                            )
                        )
                        self.assertTrue(
                            any(
                                "No traceable video detection evaluation data"
                                in element.value
                                for element in app.info
                            )
                        )
                        performance_page_text = "\n".join(
                            element.value
                            for collection in (
                                app.markdown,
                                app.info,
                                app.warning,
                                app.caption,
                            )
                            for element in collection
                        )
                        self.assertIn("Image detection evaluation", performance_page_text)
                        self.assertIn("Video detection evaluation", performance_page_text)
                        self.assertTrue(
                            any(
                                "Detection History contains user activity"
                                in element.value
                                for element in app.caption
                            )
                        )
                        for misleading_value in (
                            "0.500",
                            "358 fake",
                            "358 real",
                            "XceptionNet",
                            "EfficientNet-B4",
                            "ViT-B/16",
                            "localStorage",
                        ):
                            with self.subTest(misleading_value=misleading_value):
                                self.assertNotIn(
                                    misleading_value.lower(),
                                    performance_page_text.lower(),
                                )
                        self.assertIn(
                            "Cross-model comparisons are withheld",
                            "\n".join(element.value for element in app.info),
                        )

                        app.radio(key="project_navigation").set_value(
                            "Detection History"
                        ).run()
                        deletion_options = app.selectbox(
                            key="history_delete_selection"
                        ).options
                        self.assertGreater(len(deletion_options), 1)
                        app.selectbox(key="history_delete_selection").set_value(
                            deletion_options[1]
                        ).run()
                        app.button(key="delete_history_record").click().run()
                        self.assertFalse(app.exception, app.exception)
                        history = api_test_client.get("/api/history").json()
                        self.assertEqual(history["total"], 1)
            finally:
                engine.dispose()


if __name__ == "__main__":
    unittest.main()
