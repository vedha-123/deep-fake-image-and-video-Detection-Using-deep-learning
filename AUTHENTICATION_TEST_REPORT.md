# Authentication Test Report

## Execution

**Date:** 2026-12-19  
**Environment:** Python 3.12, `~/.venvs/deepfake-forensics`  
**Command:**

```powershell
& "$envPath\Scripts\python.exe" -m unittest discover -s tests -v
```

**Result:** 31 tests ran in 40.508 seconds; all 31 passed.

The dependency consistency check also passed:

```text
No broken requirements found.
```

## Authentication coverage

- Registration succeeds; stored passwords are Argon2id hashes and profile
  responses do not include passwords or hashes.
- Duplicate normalized emails/usernames return `409`; malformed email and
  too-short passwords return `422`.
- Login succeeds with username, returns only the public profile, and sets an
  HttpOnly, Secure, SameSite=Strict cookie. Incorrect/unknown credentials
  return the same generic `401`; repeated failures return `429`.
- Expired sessions are rejected; logout revokes the stored session and
  subsequent `/me` and protected API requests are denied.
- Unauthenticated requests to detection, history, metrics, and model endpoints
  are denied; `/api/health` remains available.
- Each user sees only their own history. Requests for another user's record
  return `404`, including deletion; unassigned legacy records remain stored
  but are not returned.
- New detections are associated with the authenticated user. Reusing another
  user's idempotency key cannot return that user's detection result.
- Streamlit tests cover the unauthenticated login gate, password confirmation,
  registration/login, protected page navigation, logout, and clearing the
  server-side session state.
- The frontend/API integration test completed real image and video detection
  workflows using the existing models.
- SQLite migration testing confirmed an existing history row is preserved and
  receives a null owner rather than being dropped or assigned arbitrarily.

## Warnings

The run emitted non-fatal TensorFlow/Keras deprecation and oneDNN notices and
Streamlit `AppTest` context warnings. The expected cross-user idempotency
collision also emitted a warning and correctly returned `409` without exposing
the other user's record. No test failures occurred.
