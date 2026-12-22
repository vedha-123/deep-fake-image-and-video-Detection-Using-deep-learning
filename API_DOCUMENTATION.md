# API Documentation

## Local setup

Install the requirements from the project root and start the backend:

```powershell
Set-Location 'C:\Users\LENOVO\Desktop\deep-fake-image-and-video-Detection-Using-deep-learning-main\deep-fake-image-and-video-Detection-Using-deep-learning-main'
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
$env:DEEPFAKE_MOBILENETV2_MODEL = 'D:\Deepfake_Project\models\mobilenetv2_deepfake.keras'
$env:DEEPFAKE_DATABASE_PATH = 'D:\Deepfake_Project\database\deepfake_detection.db'
$env:DEEPFAKE_AUTH_COOKIE_SECURE = 'false' # local HTTP only
& "$envPath\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start Streamlit:

```powershell
Set-Location 'C:\Users\LENOVO\Desktop\deep-fake-image-and-video-Detection-Using-deep-learning-main\deep-fake-image-and-video-Detection-Using-deep-learning-main'
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
$env:DEEPFAKE_API_URL = 'http://127.0.0.1:8000'
& "$envPath\Scripts\python.exe" -m streamlit run app.py
```

The backend defaults to `http://127.0.0.1:8000`; override it in the frontend
with `DEEPFAKE_API_URL`. `DEEPFAKE_CORS_ORIGINS` may be set to a comma-separated
list of approved Streamlit origins. Default CORS origins are the two local
Streamlit addresses. Interactive API documentation is available at
`http://127.0.0.1:8000/docs`.

The API uses an opaque random session token in an HttpOnly, SameSite=Strict
cookie. The token is not included in JSON responses; only its SHA-256 hash is
stored in SQLite. The default cookie setting is `Secure`; local HTTP development
must explicitly set `DEEPFAKE_AUTH_COOKIE_SECURE=false`. Set it to `true` for
HTTPS deployments. Sessions last 12 hours by default; configure a positive
`DEEPFAKE_SESSION_TTL_SECONDS` value to change the lifetime. No signing secret
or default password is used.

## Endpoints

All routes use the `/api` prefix and exchange JSON except multipart detection
uploads.

### `GET /api/health`

Checks the backend and executes a database query.

```json
{"status": "ok", "database": "ok"}
```

Returns `503` if the database cannot be reached.

### `POST /api/auth/register`

Creates an active user with the default `user` role. Email and username are
normalized before uniqueness checks; usernames allow 3–32 letters, numbers,
periods, underscores, and hyphens. Passwords must be 12–128 characters and are
hashed with Argon2id.

Request:

```json
{
  "full_name": "Example User",
  "email": "user@example.com",
  "username": "example_user",
  "password": "<password>"
}
```

Returns `201` with the public user profile only. Passwords and password hashes
are never returned. Invalid input returns `422`; a duplicate email or username
returns `409`.

### `POST /api/auth/login`

Request:

```json
{
  "identifier": "example_user or user@example.com",
  "password": "<password>"
}
```

On success returns the public user profile and sets the session cookie. The raw
session token is not returned in the JSON body. Invalid credentials return a
generic `401`; repeated failures are rate-limited (5 per identifier or 30 per
client IP in a 15-minute window) with `429` and `Retry-After`.

### `GET /api/auth/me`

Requires the session cookie and returns the current public user profile. Expired,
revoked, missing, or inactive-user sessions return `401`.

### `POST /api/auth/logout`

Requires the session cookie, revokes that specific session in SQLite, and clears
the cookie. Returns `204 No Content`.

### Protected API routes

`POST /api/detect/image`, `POST /api/detect/video`, all `/api/history` routes,
`GET /api/metrics`, and `GET /api/models` require an authenticated session.
`GET /api/health`, registration, and login are public. The authenticated user is
resolved from the server-validated cookie; clients cannot choose a `user_id`.

### `POST /api/detect/image`

Multipart form field: `file`. Accepts JPG, JPEG, or PNG up to 25 MB. Optional
`Idempotency-Key` header: UUID to safely retry the same request.

The service converts the image to RGB, resizes to 224 × 224, applies the
existing MobileNetV2 `preprocess_input`, predicts with the configured
checkpoint, and persists the actual result. The predicted-class score is in
`[0, 1]`; it is model confidence, not a verified probability. The raw sigmoid
output is included separately. Grad-CAM is included when gradients and a
suitable convolution layer are available; an explanation failure does not
replace a successful classification.

Schema illustration (angle-bracket values are descriptions, not literal
responses):

```json
{
  "id": "<database-generated id>",
  "filename": "<sanitized uploaded filename>",
  "detection_type": "IMAGE",
  "predicted_class": "<REAL or FAKE from model output>",
  "prediction_score": "<actual predicted-class score>",
  "model_name": "MobileNetV2",
  "processing_time": "<actual elapsed seconds>",
  "created_at": "<UTC timestamp>",
  "status": "SUCCESS",
  "request_id": "<UUID or null>",
  "raw_sigmoid_output": "<actual sigmoid output for REAL class>",
  "explanation": {
    "heatmap_png_base64": "<Grad-CAM PNG encoded as base64>",
    "overlay_png_base64": "<overlay PNG encoded as base64>",
    "layer": "<selected convolution layer>"
  },
  "explanation_error": null
}
```

### `POST /api/detect/video`

Multipart form field: `file`. Accepts MP4, MOV, AVI, or MKV up to 200 MB.
Optional `Idempotency-Key` header follows the image route behavior. The API
validates the video, uses the existing sampled-frame/face-detection CNN
pipeline, and removes its temporary upload after processing. The response
includes the clip-level result, `face_detections`, and `score_variation`.
`score_variation` is the spread of scores across detected faces, not a temporal
signal. The legacy `average_change` response field remains for compatibility
and is `null`; no frame-aligned or tracked-face change metric is computed.

The default processing limits are 60 seconds, 1,800 decoded frames, 2,073,600
pixels per frame, and one concurrent video job per backend process. Configure
them with positive integer environment variables:
`DEEPFAKE_MAX_VIDEO_DURATION_SECONDS`,
`DEEPFAKE_MAX_VIDEO_FRAMES`,
`DEEPFAKE_MAX_VIDEO_PIXELS`, and
`DEEPFAKE_MAX_CONCURRENT_VIDEO_PROCESSING`. Multi-worker deployments apply the
concurrency cap independently in each worker. The existing 200 MB upload cap
is unchanged.

### `GET /api/history`

Returns one page of records ordered newest first:

```text
/api/history?page=1&page_size=20&detection_type=IMAGE&predicted_class=FAKE&status=SUCCESS&filename=sample
```

All filters are optional. `page` is at least 1; `page_size` is 1–100.
`detection_type` is `IMAGE` or `VIDEO`, `predicted_class` is `REAL` or `FAKE`,
and `status` is `SUCCESS` or `FAILED`. The API applies an ownership filter to
every query, so each user sees only their own records. Legacy rows with no
assigned owner remain preserved but are not shown to users.

Response envelope:

```json
{
  "items": ["<DetectionHistoryRead records>"],
  "page": 1,
  "page_size": 20,
  "total": "<matching record count>"
}
```

### `GET /api/history/{id}`

Returns one record owned by the current user, or `404` if it does not exist or
belongs to another user.

### `DELETE /api/history/{id}`

Deletes one history record owned by the current user, records the deletion in
application logs, and returns `204 No Content`. Returns `404` if the ID does not
exist or belongs to another user.

### `GET /api/metrics`

Returns only stored evaluation records and their count. Accepts optional
`model_name` filter. Metric fields are accuracy, precision, recall, F1, optional
ROC AUC, and evaluation date. There is intentionally no endpoint that creates
or fabricates metrics.

The Streamlit performance page displays aggregate metrics only when
`evaluation_source` is version-1 JSON containing `evaluation_type`
(`validation` or `independent_test`), `checkpoint_sha256`, `dataset_sha256`,
positive `sample_count`, `source_group_disjoint`, and
`label_mapping` (`{"FAKE": 0, "REAL": 1}` or its inverse). An
`independent_test` record must declare `source_group_disjoint: true`. Optional
`per_class_metrics` must include per-class precision, recall, F1, and support.
Optional `confusion_matrix` must contain nonnegative integer counts keyed by
actual and predicted `FAKE`/`REAL` labels, and its total must equal
`sample_count`. Invalid or absent provenance causes the UI to omit that metric
record. These fields provide traceability metadata, not independent proof that
the referenced evaluation was conducted correctly. No current schema fields
store evaluation provenance or confusion counts separately; they are carried
in the existing `evaluation_source` string without changing the database
schema.

### `GET /api/models`

Returns the configured model names, tasks, architectures, and whether the
expected checkpoint files are present. It does not expose filesystem paths.

## Common error responses

Errors use FastAPI's JSON `detail` field. Common statuses include:

- `413`: upload exceeds the image or video size limit.
- `415`: filename extension is unsupported.
- `422`: invalid image/video content or video inference could not complete.
- `401`: missing, expired, revoked, or invalid authentication session.
- `409`: duplicate account or conflicting idempotency key.
- `429`: login attempts exceeded the rate limit.
- `429`: all configured video-processing slots are occupied; retry after the
  supplied `Retry-After` delay.
- `500`: image model inference failed.
- `503`: configured model or database is unavailable.
- `404`: requested history record does not exist.

Temporary video files are cleaned up after success or failure. Uploaded media
is not persisted. The API binds to loopback by default in the run instructions;
do not expose it publicly without HTTPS, secure cookie configuration, and
appropriate deployment controls.
