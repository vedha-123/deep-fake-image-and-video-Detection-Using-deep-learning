import hashlib
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.main import create_app
from database.db import create_database_engine, get_db, initialize_database
from database.models import User, UserSession, utc_now


class AuthenticationApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "auth-test.sqlite"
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
        self.client = TestClient(self.app, base_url="https://testserver")
        self.secure_cookie_setting = patch.dict(
            "os.environ",
            {"DEEPFAKE_AUTH_COOKIE_SECURE": "true"},
        )
        self.secure_cookie_setting.start()

    def tearDown(self):
        self.secure_cookie_setting.stop()
        self.client.close()
        self.engine.dispose()
        self.temporary_directory.cleanup()

    @staticmethod
    def registration_payload():
        return {
            "full_name": "Test User",
            "email": "Test.User@example.com",
            "username": "Test_User",
            "password": "a-reasonable-long-password",
        }

    def register_user(self):
        return self.client.post(
            "/api/auth/register",
            json=self.registration_payload(),
        )

    def login_user(self):
        return self.client.post(
            "/api/auth/login",
            json={
                "identifier": "test_user",
                "password": "a-reasonable-long-password",
            },
        )

    def test_registration_hashes_password_and_returns_only_public_fields(self):
        response = self.register_user()

        self.assertEqual(response.status_code, 201, response.text)
        user = response.json()
        self.assertEqual(user["username"], "test_user")
        self.assertEqual(user["email"], "test.user@example.com")
        self.assertNotIn("password_hash", user)
        self.assertNotIn("password", user)

        with self.session_factory() as session:
            session_count = session.scalar(
                select(func.count(UserSession.id))
            )
            registered = session.get(User, user["id"])
            self.assertEqual(session_count, 0)
            self.assertNotEqual(
                registered.password_hash,
                self.registration_payload()["password"],
            )
            self.assertTrue(registered.password_hash.startswith("$argon2id$"))

    def test_duplicate_registration_is_rejected_case_insensitively(self):
        self.assertEqual(self.register_user().status_code, 201)
        duplicate = self.client.post(
            "/api/auth/register",
            json={
                **self.registration_payload(),
                "email": "TEST.USER@example.com",
                "username": "another_user",
            },
        )

        self.assertEqual(duplicate.status_code, 409)

    def test_invalid_email_and_weak_password_are_rejected(self):
        invalid_email = self.client.post(
            "/api/auth/register",
            json={**self.registration_payload(), "email": "not-an-email"},
        )
        weak_password = self.client.post(
            "/api/auth/register",
            json={**self.registration_payload(), "password": "short"},
        )

        self.assertEqual(invalid_email.status_code, 422)
        self.assertEqual(weak_password.status_code, 422)

    def test_login_returns_profile_and_sets_secure_httponly_cookie(self):
        self.assertEqual(self.register_user().status_code, 201)
        response = self.login_user()

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["username"], "test_user")
        self.assertNotIn("session_token", response.json())
        self.assertNotIn("password_hash", response.json())
        cookie_header = response.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie_header)
        self.assertIn("secure", cookie_header)
        self.assertIn("samesite=strict", cookie_header)

        with self.session_factory() as session:
            saved_session = session.scalar(select(UserSession))
            self.assertIsNotNone(saved_session)
            self.assertEqual(len(saved_session.session_token_hash), 64)
            self.assertEqual(
                saved_session.session_token_hash,
                hashlib.sha256(
                    self.client.cookies.get("deepfake_session").encode("utf-8")
                ).hexdigest(),
            )

    def test_wrong_password_is_rejected_and_repeated_attempts_are_limited(self):
        self.assertEqual(self.register_user().status_code, 201)
        bad_login_payload = {
            "identifier": "test_user",
            "password": "incorrect-password",
        }

        for _ in range(5):
            response = self.client.post(
                "/api/auth/login",
                json=bad_login_payload,
            )
            self.assertEqual(response.status_code, 401)

        limited = self.client.post(
            "/api/auth/login",
            json=bad_login_payload,
        )
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.headers["retry-after"], "900")

    def test_unknown_user_login_uses_same_authentication_error(self):
        response = self.client.post(
            "/api/auth/login",
            json={
                "identifier": "nobody@example.com",
                "password": "a-reasonable-long-password",
            },
        )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.json()["detail"],
            "Invalid username/email or password.",
        )

    def test_me_requires_login_and_expired_session_is_rejected(self):
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)
        self.assertEqual(self.register_user().status_code, 201)
        self.assertEqual(self.login_user().status_code, 200)

        raw_token = self.client.cookies.get("deepfake_session")
        token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        with self.session_factory() as session:
            saved_session = session.scalar(
                select(UserSession).where(
                    UserSession.session_token_hash == token_hash
                )
            )
            saved_session.expires_at = utc_now() - timedelta(seconds=1)
            session.commit()

        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

    def test_logout_revokes_the_current_session(self):
        self.assertEqual(self.register_user().status_code, 201)
        self.assertEqual(self.login_user().status_code, 200)

        logged_out = self.client.post("/api/auth/logout")
        self.assertEqual(logged_out.status_code, 204)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)

        with self.session_factory() as session:
            saved_session = session.scalar(select(UserSession))
            self.assertIsNotNone(saved_session.revoked_at)


if __name__ == "__main__":
    unittest.main()
