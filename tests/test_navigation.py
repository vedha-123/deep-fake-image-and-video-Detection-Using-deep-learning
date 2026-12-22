import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import create_app
from database.db import create_database_engine, get_db, initialize_database


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
PAGES = (
    "Home Dashboard",
    "Image Detection",
    "Video Detection",
    "Model Performance",
    "Detection History",
    "About Project",
)


@contextmanager
def _app_test_environment():
    with tempfile.TemporaryDirectory() as temporary_directory:
        database_path = Path(temporary_directory) / "navigation-test.sqlite"
        engine = create_database_engine(
            f"sqlite:///{database_path.as_posix()}"
        )
        initialize_database(engine)

        from sqlalchemy.orm import sessionmaker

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
                    app = AppTest.from_file(
                        str(APP_PATH),
                        default_timeout=60,
                    ).run()
                    yield app, api_test_client
        finally:
            engine.dispose()


def _register_and_login_through_ui(app):
    app.button(key="show_registration").click().run()
    app.text_input(key="auth_register_full_name").set_value("Navigation Test User")
    app.text_input(key="auth_register_email").set_value("navigation@example.com")
    app.text_input(key="auth_register_username").set_value("navigation_user")
    app.text_input(key="auth_register_password").set_value("first-password-value")
    app.text_input(key="auth_register_confirm_password").set_value(
        "different-password-value"
    )
    app.button(key="auth_register_submit").click().run()
    assert any("passwords do not match" in element.value.lower() for element in app.error)

    password = "a-reasonable-long-password"
    app.text_input(key="auth_register_password").set_value(password)
    app.text_input(key="auth_register_confirm_password").set_value(password)
    app.button(key="auth_register_submit").click().run()
    assert any(
        "account has been created" in element.value.lower()
        for element in app.success
    )

    app.text_input(key="auth_login_identifier").set_value("navigation_user")
    app.text_input(key="auth_login_password").set_value(password)
    app.button(key="auth_login_submit").click().run()
    assert not app.exception, app.exception


class NavigationSmokeTests(unittest.TestCase):
    def test_login_gate_shows_sign_in_without_dashboard_navigation(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(any(item.key == "auth_login_identifier" for item in app.text_input))
        self.assertFalse(app.sidebar.radio)

    def test_all_pages_render_without_exceptions(self):
        with _app_test_environment() as (app, _api_test_client):
            _register_and_login_through_ui(app)

            for page in PAGES:
                with self.subTest(page=page):
                    app.sidebar.radio[0].set_value(page).run()
                    self.assertEqual(app.session_state["project_navigation"], page)
                    self.assertFalse(app.exception, app.exception)

    def test_video_upload_can_be_cleared(self):
        sample_video = PROJECT_ROOT / "sample_video.mp4"
        with _app_test_environment() as (app, _api_test_client):
            _register_and_login_through_ui(app)
            app.sidebar.radio[0].set_value("Video Detection").run()
            app.file_uploader[0].upload(
                sample_video.name,
                sample_video.read_bytes(),
            ).run()
            self.assertFalse(app.exception, app.exception)

            app.button(key="clear_video").click().run()

            self.assertFalse(app.exception, app.exception)
            self.assertIsNone(app.file_uploader[0].value)

    def test_logout_clears_session_and_returns_to_login(self):
        with _app_test_environment() as (app, api_test_client):
            _register_and_login_through_ui(app)

            app.sidebar.button(key="sign_out").click().run()

            self.assertFalse(app.exception, app.exception)
            self.assertTrue(any(item.key == "auth_login_identifier" for item in app.text_input))
            self.assertFalse(app.sidebar.radio)
            self.assertEqual(api_test_client.get("/api/history").status_code, 401)


if __name__ == "__main__":
    unittest.main()
