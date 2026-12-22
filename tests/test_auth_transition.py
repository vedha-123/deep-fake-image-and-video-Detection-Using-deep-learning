import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from backend.main import create_app
from database.db import create_database_engine, get_db, initialize_database
from database.models import User, UserSession


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
TEST_RUN_ID = uuid4().hex


class AuthRequestRecorder:
    def __init__(self, client: TestClient, run_id: str):
        self.client = client
        self.run_id = run_id
        self.action_id = "unattributed"
        self.events: list[dict[str, object]] = []

    @contextmanager
    def action(self, action_id: str):
        previous_action_id = self.action_id
        self.action_id = action_id
        try:
            yield
        finally:
            self.action_id = previous_action_id

    def record(self, method: str, route: str, status: int) -> None:
        self.events.append(
            {
                "test_run_id": self.run_id,
                "test_action_id": self.action_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "method": method.upper(),
                "api_route": route,
                "response_status": status,
            }
        )

    def forward(self, _session, method: str, url: str, **kwargs):
        kwargs.pop("timeout", None)
        route = urlsplit(url).path
        response = self.client.request(method, route, **kwargs)
        self.record(method, route, response.status_code)
        response.ok = response.is_success
        return response


class AuthenticationTransitionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "auth-transition.sqlite"
        self.engine = create_database_engine(
            f"sqlite:///{database_path.as_posix()}"
        )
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
        self.api_client = TestClient(self.app, base_url="https://testserver")
        self.recorder = AuthRequestRecorder(self.api_client, TEST_RUN_ID)
        self.environment_patch = patch.dict(
            os.environ,
            {
                "DEEPFAKE_API_URL": "http://127.0.0.1:8000",
                "DEEPFAKE_AUTH_COOKIE_SECURE": "true",
            },
        )
        self.environment_patch.start()

        def forward_request(session, method, url, **kwargs):
            return self.recorder.forward(session, method, url, **kwargs)

        self.request_patch = patch(
            "requests.Session.request",
            new=forward_request,
        )
        self.request_patch.start()

    def tearDown(self):
        print(
            "AUTH_TEST_CORRELATION "
            + json.dumps(self.recorder.events, separators=(",", ":"))
        )
        self.request_patch.stop()
        self.environment_patch.stop()
        self.api_client.close()
        self.engine.dispose()
        self.temporary_directory.cleanup()

    def user_count(self) -> int:
        with self.session_factory() as session:
            return session.scalar(select(func.count(User.id))) or 0

    def session_count(self) -> int:
        with self.session_factory() as session:
            return session.scalar(select(func.count(UserSession.id))) or 0

    def register_payload(self) -> dict[str, str]:
        return {
            "full_name": "Transition Test User",
            "email": "transition-test@example.com",
            "username": "transition_test",
            "password": "a-reasonable-long-password",
        }

    def render_app(self, action_id: str = "initial-render") -> AppTest:
        with self.recorder.action(action_id):
            app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception, app.exception)
        return app

    def api_request(self, action_id: str, method: str, route: str, **kwargs):
        with self.recorder.action(action_id):
            response = self.api_client.request(method, route, **kwargs)
            self.recorder.record(method, route, response.status_code)
        return response

    def test_opening_registration_makes_no_auth_requests_or_records(self):
        app = self.render_app()
        self.assertEqual(self.recorder.events, [])
        self.assertEqual(self.user_count(), 0)
        self.assertEqual(self.session_count(), 0)

        with self.recorder.action("open-registration"):
            app.button(key="show_registration").click().run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(
            any("Create your account" in item.value for item in app.markdown)
        )
        self.assertEqual(self.recorder.events, [])
        self.assertEqual(self.user_count(), 0)
        self.assertEqual(self.session_count(), 0)

    def test_invalid_registration_returns_422_without_creating_records(self):
        app = self.render_app()
        with self.recorder.action("open-registration"):
            app.button(key="show_registration").click().run()

        with self.recorder.action("fill-invalid-registration"):
            app.text_input(key="auth_register_full_name").set_value("Test User")
            app.text_input(key="auth_register_email").set_value("not-an-email")
            app.text_input(key="auth_register_username").set_value("transition_test")
            app.text_input(key="auth_register_password").set_value(
                "a-reasonable-long-password"
            )
            app.text_input(key="auth_register_confirm_password").set_value(
                "a-reasonable-long-password"
            )

        with self.recorder.action("submit-invalid-registration"):
            app.button(key="auth_register_submit").click().run()

        register_events = [
            event
            for event in self.recorder.events
            if event["api_route"] == "/api/auth/register"
        ]
        self.assertEqual(len(register_events), 1)
        self.assertEqual(register_events[0]["response_status"], 422)
        self.assertFalse(
            any(event["api_route"] == "/api/auth/login" for event in self.recorder.events)
        )
        self.assertTrue(app.error)
        self.assertEqual(self.user_count(), 0)
        self.assertEqual(self.session_count(), 0)

    def test_successful_registration_creates_one_user_without_login(self):
        app = self.render_app()
        with self.recorder.action("open-registration"):
            app.button(key="show_registration").click().run()

        with self.recorder.action("fill-valid-registration"):
            app.text_input(key="auth_register_full_name").set_value("Test User")
            app.text_input(key="auth_register_email").set_value(
                "transition-test@example.com"
            )
            app.text_input(key="auth_register_username").set_value(
                "transition_test"
            )
            app.text_input(key="auth_register_password").set_value(
                "a-reasonable-long-password"
            )
            app.text_input(key="auth_register_confirm_password").set_value(
                "a-reasonable-long-password"
            )

        with self.recorder.action("submit-valid-registration"):
            app.button(key="auth_register_submit").click().run()

        register_events = [
            event
            for event in self.recorder.events
            if event["api_route"] == "/api/auth/register"
        ]
        self.assertEqual(len(register_events), 1)
        self.assertEqual(register_events[0]["response_status"], 201)
        self.assertFalse(
            any(event["api_route"] == "/api/auth/login" for event in self.recorder.events)
        )
        self.assertTrue(
            any("account has been created" in item.value.lower() for item in app.success)
        )
        self.assertTrue(
            any(item.key == "auth_login_identifier" for item in app.text_input)
        )
        self.assertEqual(self.user_count(), 1)
        self.assertEqual(self.session_count(), 0)

    def test_invalid_and_successful_login_reruns_and_logout(self):
        registration = self.api_request(
            "seed-test-user",
            "POST",
            "/api/auth/register",
            json=self.register_payload(),
        )
        self.assertEqual(registration.status_code, 201)

        app = self.render_app()
        with self.recorder.action("fill-invalid-login"):
            app.text_input(key="auth_login_identifier").set_value(
                "transition_test"
            )
            app.text_input(key="auth_login_password").set_value(
                "not-the-test-password"
            )
        with self.recorder.action("submit-invalid-login"):
            app.button(key="auth_login_submit").click().run()

        failed_login_events = [
            event
            for event in self.recorder.events
            if event["test_action_id"] == "submit-invalid-login"
            and event["api_route"] == "/api/auth/login"
        ]
        self.assertEqual(len(failed_login_events), 1)
        self.assertEqual(failed_login_events[0]["response_status"], 401)
        self.assertEqual(self.session_count(), 0)

        with self.recorder.action("fill-valid-login"):
            app.text_input(key="auth_login_identifier").set_value(
                "transition_test"
            )
            app.text_input(key="auth_login_password").set_value(
                "a-reasonable-long-password"
            )
        with self.recorder.action("submit-valid-login"):
            app.button(key="auth_login_submit").click().run()

        successful_login_events = [
            event
            for event in self.recorder.events
            if event["test_action_id"] == "submit-valid-login"
            and event["api_route"] == "/api/auth/login"
        ]
        self.assertEqual(len(successful_login_events), 1)
        self.assertEqual(successful_login_events[0]["response_status"], 200)
        self.assertEqual(self.session_count(), 1)
        self.assertTrue(app.sidebar.radio)

        before_rerun_count = len(self.recorder.events)
        with self.recorder.action("ordinary-streamlit-rerun"):
            app.run()
        rerun_events = self.recorder.events[before_rerun_count:]
        self.assertFalse(
            any(
                event["api_route"]
                in {"/api/auth/register", "/api/auth/login", "/api/auth/logout"}
                for event in rerun_events
            )
        )

        with self.recorder.action("logout"):
            app.sidebar.button(key="sign_out").click().run()
        logout_events = [
            event
            for event in self.recorder.events
            if event["test_action_id"] == "logout"
            and event["api_route"] == "/api/auth/logout"
        ]
        self.assertEqual(len(logout_events), 1)
        self.assertEqual(logout_events[0]["response_status"], 204)
        self.assertEqual(self.session_count(), 1)
        with self.session_factory() as session:
            saved_session = session.scalar(select(UserSession))
            self.assertIsNotNone(saved_session.revoked_at)
        self.assertTrue(
            any(item.key == "auth_login_identifier" for item in app.text_input)
        )

    def test_two_independent_api_clients_do_not_share_authentication(self):
        second_client = TestClient(self.app, base_url="https://testserver")
        try:
            registration = self.api_request(
                "client-a-register",
                "POST",
                "/api/auth/register",
                json=self.register_payload(),
            )
            self.assertEqual(registration.status_code, 201)
            login = self.api_request(
                "client-a-login",
                "POST",
                "/api/auth/login",
                json={
                    "identifier": "transition_test",
                    "password": "a-reasonable-long-password",
                },
            )
            self.assertEqual(login.status_code, 200)
            self.assertEqual(self.api_client.get("/api/auth/me").status_code, 200)

            with self.recorder.action("client-b-me"):
                response = second_client.get("/api/auth/me")
                self.recorder.record("GET", "/api/auth/me", response.status_code)

            self.assertEqual(response.status_code, 401)
            self.assertEqual(self.session_count(), 1)
        finally:
            second_client.close()


if __name__ == "__main__":
    unittest.main()
