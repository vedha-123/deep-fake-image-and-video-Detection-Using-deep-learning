# Deepfake Image and Video Detection

A local Streamlit workspace for inspecting image and video authenticity with the project's trained models. The dashboard does not invent predictions or evaluation metrics.

## Authoritative application pipelines

- **Image inference:** FastAPI's `backend/services/detection_service.py` uses the selected `D:\Deepfake_Project\models\mobilenetv2_deepfake.keras` checkpoint by default (`DEEPFAKE_MOBILENETV2_MODEL` overrides its path, not its identity). The image is converted to RGB, resized to 224 × 224 with PIL bilinear interpolation, and passed through MobileNetV2 `preprocess_input`. D: MobileNetV2 training and validation use Keras' nearest-neighbor resize default, so interpolation is not identical; the deployed transform and selected checkpoint are intentionally unchanged. Sigmoid output 1 is REAL; output 0 is FAKE.
- **Video inference:** FastAPI delegates to `src/video_detection.py`, which loads this application's `models\deepfake_model.keras`. It samples every other frame, detects faces with the Haar cascade, crops each face, converts it to RGB, resizes to 224 × 224, scales pixels to [0, 1], and averages face scores for the clip. Output 1 is REAL; output 0 is FAKE. This is sampled-face CNN aggregation, not an LSTM. Across-face score spread is descriptive only; faces are not tracked and it is not temporal evidence.
- **Checkpoint distinction:** D: `models\deepfake_video_cnn.keras` is an experimental still-image CNN checkpoint used by D: evaluation scripts; it is not the deployed video checkpoint and must not replace the C: app's `models\deepfake_model.keras`. D: `video_prediction.py` is a separate temporal experiment: it extracts features with the C: app CNN and classifies them with D: `models\cnn_lstm_best.keras`.
- **Other temporal experiment:** D: MobileNetV2-LSTM extracts features with D: `models\mobilenetv2_deepfake.keras` and uses `models\mobilenetv2_lstm_best.keras`. It is not wired into the application.
- **Labels:** deployed image CNN, deployed video CNN, and CNN-LSTM use 0 = FAKE and 1 = REAL. The separate MobileNetV2-LSTM uses 0 = REAL and 1 = FAKE; do not share thresholds or label decoding between the two LSTM experiments.
- **Preprocessing caveat:** MobileNetV2 image training/validation and deployed inference use RGB images, 224 × 224 inputs, and `preprocess_input`, but training/validation resize with nearest interpolation while inference uses bilinear. A prior same-validation diagnostic found 48 of 409 predictions changed between these transforms. Changing the deployed transform could therefore change results; retain bilinear for the selected checkpoint until a separately approved candidate is trained and evaluated with matching preprocessing. The custom video CNN uses [0, 1] pixels, but its deployed video path feeds face crops while training/evaluation use still images; that domain difference remains an evaluation limitation.

- **History:** detection results are persisted in SQLite and associated with the signed-in user. Existing records are preserved as unassigned history; uploaded media files are not stored in the database.
- **Authentication:** users register and sign in through FastAPI. Passwords use Argon2id hashes; expiring, revocable sessions are held in a server-side Streamlit API client and sent as HttpOnly cookies.
- **Backend:** FastAPI serves inference, authentication, user-scoped history, metrics, and model-status endpoints. Protected endpoints require an active session.
- **Metrics:** only evaluation records with structured split/provenance metadata are shown; inference confidence is not used as a performance metric. Independent test claims require a source-group-disjoint designation. No independent source-disjoint test result is currently available.

The image model path can be configured with `DEEPFAKE_MOBILENETV2_MODEL`; the video checkpoint remains relative to this application. The D: research project has its own `requirements.txt` and these optional path overrides: `DEEPFAKE_PROJECT_ROOT`, `DEEPFAKE_APP_ROOT`, `DEEPFAKE_SOURCE_DATASET_ROOT`, `DEEPFAKE_CNN_FEATURE_MODEL`, and `DEEPFAKE_EXTRA_VIDEO_ROOT`. Defaults preserve the currently selected files and data locations; an explicit model override does not fall back to another checkpoint.

### Video processing limits

The existing 200 MiB upload cap remains in force. Additional per-process defaults are:

| Environment variable | Default | Meaning |
|---|---:|---|
| `DEEPFAKE_MAX_VIDEO_DURATION_SECONDS` | `60` | Maximum verified duration. |
| `DEEPFAKE_MAX_VIDEO_FRAMES` | `1800` | Maximum decoded frames, including frames not sampled for prediction. |
| `DEEPFAKE_MAX_VIDEO_PIXELS` | `2073600` | Maximum pixels in a decoded frame (1920 × 1080 equivalent; orientation-independent). |
| `DEEPFAKE_MAX_CONCURRENT_VIDEO_PROCESSING` | `1` | Maximum simultaneous video jobs per backend process; excess requests receive HTTP 429. |

Set these variables in the backend process environment to override the defaults. Values must be positive integers. The per-process concurrency limit is not shared across multiple Uvicorn workers.

## Run on Windows PowerShell

Run these commands from the application project directory:

```powershell
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
if (-not (Test-Path "$envPath\Scripts\python.exe")) { py -3.12 -m venv $envPath }
& "$envPath\Scripts\python.exe" -m pip install -r requirements.txt
```

This keeps the environment outside the deeply nested project directory, avoiding Windows path-length problems during package installation. To use a different image checkpoint, replace the environment-variable path in the backend terminal with its full path, then restart the backend.

In the backend PowerShell terminal, configure the root and selected model path. These environment variables are per terminal; use the same commands in any new backend terminal. Keep the checkpoint filename unchanged unless intentionally selecting a different compatible model:

```powershell
$env:DEEPFAKE_PROJECT_ROOT = 'D:\Deepfake_Project' # change this root if the project is elsewhere
$env:DEEPFAKE_MOBILENETV2_MODEL = Join-Path $env:DEEPFAKE_PROJECT_ROOT 'models\mobilenetv2_deepfake.keras'
$env:DEEPFAKE_DATABASE_PATH = Join-Path $env:DEEPFAKE_PROJECT_ROOT 'database\deepfake_detection.db'
```

Start the backend in the first PowerShell terminal:

```powershell
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
$env:DEEPFAKE_AUTH_COOKIE_SECURE = 'false' # local HTTP only; use true behind HTTPS
& "$envPath\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal, start Streamlit:

```powershell
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
$env:DEEPFAKE_API_URL = 'http://127.0.0.1:8000'
& "$envPath\Scripts\python.exe" -m streamlit run app.py
```

The database tables are created automatically when the backend starts. Check service status at `http://127.0.0.1:8000/api/health`. Keep the backend terminal open while using the dashboard.

The local API URL uses HTTP on loopback, so the example explicitly disables the
cookie `Secure` attribute for local development. Set
`DEEPFAKE_AUTH_COOKIE_SECURE=true` when serving the API over HTTPS; do not expose
the API publicly over plain HTTP. Sessions expire after 12 hours by default.
Set `DEEPFAKE_SESSION_TTL_SECONDS` to a positive integer to change that duration.
The authentication uses random opaque session tokens and does not require a
signing secret or hardcoded key.

## Run the navigation smoke tests

```powershell
$envPath = Join-Path $env:USERPROFILE '.venvs\deepfake-forensics'
& "$envPath\Scripts\python.exe" -m unittest discover -s tests
```

## Evaluation limitations

The Model Performance page displays aggregate metrics only when `evaluation_source` contains valid version-1 JSON provenance with `evaluation_type` (`validation` or `independent_test`), checkpoint and dataset SHA-256 values, positive `sample_count`, `source_group_disjoint`, and the label mapping. Independent-test records must declare source-group separation. Optional per-class metrics and confusion counts are shown only when valid and, for confusion counts, when the counts sum to `sample_count`. These source declarations are traceability metadata, not independent cryptographic proof that an evaluation was conducted correctly. No demonstration metrics are seeded. Existing project scores are validation or exploratory results, not independent test results; source-video separation for the image-level split has not been verified.

## Backend references

- [Database schema and lifecycle](./DATABASE_DESIGN.md)
- [API endpoints and local setup](./API_DOCUMENTATION.md)
- [Executed test report](./DATABASE_TEST_REPORT.md)
- [Authentication test report](./AUTHENTICATION_TEST_REPORT.md)

The training and dataset-preparation scripts are separate from the dashboard. Running them can create or replace artifacts depending on the script; back up files and review the script's output paths before training or data generation. The dashboard workflow performs inference and stores result metadata, but does not train models or modify datasets/checkpoints.
