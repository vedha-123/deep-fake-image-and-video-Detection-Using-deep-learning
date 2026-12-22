import os
from typing import Any
from urllib.parse import urljoin

import requests


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = (5, 300)
VIDEO_REQUEST_TIMEOUT = (5, 900)
AUTH_REQUEST_TIMEOUT = (5, 15)


class ApiClientError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def api_base_url() -> str:
    return os.environ.get("DEEPFAKE_API_URL", DEFAULT_API_BASE_URL).rstrip("/") + "/"


def _request(
    method: str,
    endpoint: str,
    *,
    timeout: tuple[int, int] = REQUEST_TIMEOUT,
    http_session: requests.Session | None = None,
    **kwargs: Any,
) -> Any:
    url = urljoin(api_base_url(), endpoint.lstrip("/"))
    try:
        if http_session is None:
            response = requests.request(method, url, timeout=timeout, **kwargs)
        else:
            response = http_session.request(
                method,
                url,
                timeout=timeout,
                **kwargs,
            )
    except requests.Timeout as error:
        raise ApiClientError(
            "The detection service timed out. Try again after checking its status."
        ) from error
    except requests.ConnectionError as error:
        raise ApiClientError(
            "Cannot connect to the detection service. Start the FastAPI backend and retry."
        ) from error
    except requests.RequestException as error:
        raise ApiClientError("The detection service request failed.") from error

    if not response.ok:
        detail = "The detection service returned an error."
        try:
            response_body = response.json()
        except requests.exceptions.JSONDecodeError:
            response_body = {}
        if isinstance(response_body, dict):
            response_detail = response_body.get("detail")
            if isinstance(response_detail, str):
                detail = response_detail
            elif isinstance(response_detail, list):
                messages = [
                    item["msg"]
                    for item in response_detail
                    if isinstance(item, dict) and isinstance(item.get("msg"), str)
                ]
                if messages:
                    detail = " ".join(messages)
        raise ApiClientError(
            f"{detail} (HTTP {response.status_code})",
            status_code=response.status_code,
        )

    if response.status_code == 204:
        return None
    try:
        return response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise ApiClientError(
            "The detection service returned an invalid response."
        ) from error


def check_health() -> dict[str, Any]:
    return _request("GET", "api/health")


def detect_image(
    filename: str,
    payload: bytes,
    request_id: str,
    *,
    http_session: requests.Session | None = None,
) -> dict[str, Any]:
    return _request(
        "POST",
        "api/detect/image",
        files={"file": (filename, payload)},
        headers={"Idempotency-Key": request_id},
        timeout=REQUEST_TIMEOUT,
        http_session=http_session,
    )


def detect_video(
    filename: str,
    payload: bytes,
    request_id: str,
    *,
    http_session: requests.Session | None = None,
) -> dict[str, Any]:
    return _request(
        "POST",
        "api/detect/video",
        files={"file": (filename, payload)},
        headers={"Idempotency-Key": request_id},
        timeout=VIDEO_REQUEST_TIMEOUT,
        http_session=http_session,
    )


def get_history(
    *,
    page: int = 1,
    page_size: int = 20,
    detection_type: str | None = None,
    predicted_class: str | None = None,
    status: str | None = None,
    filename: str | None = None,
    http_session: requests.Session | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"page": page, "page_size": page_size}
    optional_filters = {
        "detection_type": detection_type,
        "predicted_class": predicted_class,
        "status": status,
        "filename": filename,
    }
    params.update(
        {
            key: value
            for key, value in optional_filters.items()
            if value is not None and value != ""
        }
    )
    return _request(
        "GET",
        "api/history",
        params=params,
        http_session=http_session,
    )


def get_history_record(
    history_id: int,
    *,
    http_session: requests.Session | None = None,
) -> dict[str, Any]:
    return _request(
        "GET",
        f"api/history/{history_id}",
        http_session=http_session,
    )


def delete_history_record(
    history_id: int,
    *,
    http_session: requests.Session | None = None,
) -> None:
    _request(
        "DELETE",
        f"api/history/{history_id}",
        http_session=http_session,
    )


def get_metrics(
    model_name: str | None = None,
    *,
    http_session: requests.Session | None = None,
) -> dict[str, Any]:
    params = {"model_name": model_name} if model_name else None
    return _request(
        "GET",
        "api/metrics",
        params=params,
        http_session=http_session,
    )


def get_models(
    *,
    http_session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    return _request("GET", "api/models", http_session=http_session)


class ApiClient:
    """A per-user transport that retains the server-issued session cookie."""

    def __init__(self) -> None:
        self._http_session = requests.Session()

    def close(self) -> None:
        self._http_session.close()

    def register(
        self,
        *,
        full_name: str,
        email: str,
        username: str,
        password: str,
    ) -> dict[str, Any]:
        return _request(
            "POST",
            "api/auth/register",
            timeout=AUTH_REQUEST_TIMEOUT,
            http_session=self._http_session,
            json={
                "full_name": full_name,
                "email": email,
                "username": username,
                "password": password,
            },
        )

    def login(self, identifier: str, password: str) -> dict[str, Any]:
        return _request(
            "POST",
            "api/auth/login",
            timeout=AUTH_REQUEST_TIMEOUT,
            http_session=self._http_session,
            json={"identifier": identifier, "password": password},
        )

    def get_me(self) -> dict[str, Any]:
        return _request(
            "GET",
            "api/auth/me",
            timeout=AUTH_REQUEST_TIMEOUT,
            http_session=self._http_session,
        )

    def logout(self) -> None:
        _request(
            "POST",
            "api/auth/logout",
            timeout=AUTH_REQUEST_TIMEOUT,
            http_session=self._http_session,
        )

    def detect_image(
        self,
        filename: str,
        payload: bytes,
        request_id: str,
    ) -> dict[str, Any]:
        return detect_image(
            filename,
            payload,
            request_id,
            http_session=self._http_session,
        )

    def detect_video(
        self,
        filename: str,
        payload: bytes,
        request_id: str,
    ) -> dict[str, Any]:
        return detect_video(
            filename,
            payload,
            request_id,
            http_session=self._http_session,
        )

    def get_history(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        detection_type: str | None = None,
        predicted_class: str | None = None,
        status: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        return get_history(
            page=page,
            page_size=page_size,
            detection_type=detection_type,
            predicted_class=predicted_class,
            status=status,
            filename=filename,
            http_session=self._http_session,
        )

    def get_history_record(self, history_id: int) -> dict[str, Any]:
        return get_history_record(
            history_id,
            http_session=self._http_session,
        )

    def delete_history_record(self, history_id: int) -> None:
        delete_history_record(
            history_id,
            http_session=self._http_session,
        )

    def get_metrics(self, model_name: str | None = None) -> dict[str, Any]:
        return get_metrics(
            model_name,
            http_session=self._http_session,
        )

    def get_models(self) -> list[dict[str, Any]]:
        return get_models(http_session=self._http_session)
