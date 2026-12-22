# Database and API Test Report

## Execution

The following command was run from the project directory with the project's
Python 3.12 environment:

```powershell
& "$envPath\Scripts\python.exe" -m unittest discover -s tests -v
```

**Result:** 16 tests ran in 95.614 seconds; all 16 passed.

Coverage included:

- SQLite table creation, record insertion/retrieval/deletion, schema validation,
  and database constraints.
- API health, upload validation/size limits, actual image inference with
  Grad-CAM, actual video inference, persisted history, history filtering and
  deletion, missing-model handling, and metrics/model endpoints.
- A simulated connection refusal at the API-client transport boundary to
  verify the actionable backend-unavailable message.
- Streamlit rendering of all six navigation pages.
- End-to-end image and video page submissions through the actual API inference
  services. These integration requests used a temporary SQLite database.

Additional verification:

- `python -m pip check`: **No broken requirements found.**
- Live local health endpoint: `{"status":"ok","database":"ok"}`.
- Read-only check of the configured database after testing: 0 detection
  records and 0 model-metric records. The test suite did not add test records
  to the configured project database.

## Warnings

The successful test run emitted non-fatal deprecation warnings from the
installed Keras/TensorFlow stack concerning NumPy scalar conversion and
`tf.reset_default_graph`. They did not cause test failures and are outside the
database/API integration changes.
