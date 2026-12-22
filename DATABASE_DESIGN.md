# Database Design

## Overview

The local FastAPI service uses SQLAlchemy with SQLite. The default database is
`D:\Deepfake_Project\database\deepfake_detection.db`. Set
`DEEPFAKE_DATABASE_PATH` to select another SQLite file, or
`DEEPFAKE_DATABASE_URL` to provide a SQLite URL. The database directory and
tables are initialized at backend startup.

Uploaded image and video bytes are never stored in SQLite. The API keeps an
image in memory during inference and writes videos to a temporary directory
that is removed after the request. Only detection metadata and results persist.

## Tables

### `detection_history`

| Column | Type | Rules |
| --- | --- | --- |
| `id` | Integer | Primary key |
| `user_id` | Integer, nullable | Foreign key to `users.id`; null for legacy/unassigned history |
| `filename` | String(255) | Required; sanitized basename |
| `detection_type` | String(10) | `IMAGE` or `VIDEO` |
| `predicted_class` | String(4), nullable | `REAL` or `FAKE`; null for a failed analysis |
| `prediction_score` | Float, nullable | In `[0, 1]`; predicted-class model score, not a verified probability |
| `model_name` | String(128) | Required |
| `processing_time` | Float | Required, non-negative seconds |
| `created_at` | DateTime | Required; UTC |
| `status` | String(10) | `SUCCESS` or `FAILED` |
| `request_id` | String(36), nullable | Unique idempotency key for request retries |

Database checks enforce allowed types/classes/statuses, score and processing
time ranges, and the relationship between status and prediction fields. A
successful record requires both a predicted class and score; failed records
have neither.

### `model_metrics`

| Column | Type | Rules |
| --- | --- | --- |
| `id` | Integer | Primary key |
| `model_name` | String(128) | Required |
| `accuracy`, `precision`, `recall`, `f1_score` | Float | Required; each in `[0, 1]` |
| `roc_auc` | Float, nullable | If present, in `[0, 1]` |
| `evaluation_date` | DateTime | Required |
| `evaluation_source` | String(1024), nullable | Provenance metadata; not exposed by the metrics API |

The application does not derive evaluation metrics from inference results and
does not seed demonstration values. The dashboard reads only records
deliberately stored in this table.

### `application_logs`

| Column | Type | Rules |
| --- | --- | --- |
| `id` | Integer | Primary key |
| `event_type` | String(64) | Required |
| `message` | String(2000) | Required; contains event metadata, not media bytes |
| `created_at` | DateTime | Required; UTC |

### `users`

| Column | Type | Rules |
| --- | --- | --- |
| `id` | Integer | Primary key |
| `full_name` | String(120) | Required |
| `email` | String(254) | Required, normalized, unique |
| `username` | String(32) | Required, normalized, unique |
| `password_hash` | String(255) | Required; Argon2id hash only |
| `role` | String(32) | Required; public registration assigns `user` |
| `created_at` | DateTime | Required; UTC |
| `is_active` | Boolean | Required; defaults to true |

### `user_sessions`

| Column | Type | Rules |
| --- | --- | --- |
| `id` | Integer | Primary key |
| `user_id` | Integer | Required foreign key to `users.id` |
| `session_token_hash` | String(64) | Required, unique SHA-256 hash; raw token is not stored |
| `created_at` | DateTime | Required; UTC |
| `expires_at` | DateTime | Required; checked on every authenticated request |
| `revoked_at` | DateTime, nullable | Set on logout |

### `auth_login_attempts`

Stores failed login-attempt timestamps with SHA-256 hashes of the normalized
identifier and client IP, not the raw identifier, IP, or password. Rows older
than the rate-limit window are cleaned as new failures are recorded.

## Indexes and relationships

Foreign keys connect `user_sessions.user_id` to `users.id` and optionally
`detection_history.user_id` to `users.id`. If a user is removed, detection rows
are retained with a null owner. Indexes support user-scoped history queries,
session lookup/expiry, login rate limits, detection-history filtering by type,
class, and date; metrics lookup by model and evaluation date; and application-log
retrieval by date. `request_id` remains globally unique for safe retry handling;
the API also scopes idempotency lookup to the authenticated owner.

## Session and schema lifecycle

SQLAlchemy sessions are created per request, rolled back after exceptions, and
closed in a `finally` block. Write failures are logged and surfaced as API
errors. `Base.metadata.create_all()` creates missing tables at startup. The
additive migration in `database/migrations.py` adds `detection_history.user_id`
only when absent and creates its index; it does not drop or recreate existing
tables. Existing history is preserved with `user_id = NULL`, because the prior
schema has no reliable owner identity. Those records are hidden from all user
history views until deliberately attributed through a separately reviewed
administrative process.
