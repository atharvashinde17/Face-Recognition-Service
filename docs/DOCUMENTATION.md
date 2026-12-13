# Face Recognition Service — Technical Documentation

A reusable REST service for face enrollment, face verification, two-blink liveness detection and audit
tracking. It is built with FastAPI, the dlib-based `face_recognition` library and MongoDB, and it follows the
*Face Recognition Service Functional Requirements Document (FRD) v1.0*.

- Live demo: https://face-recognition-service-zouj.onrender.com (API docs at `/docs`)
- Repository: https://github.com/atharvashinde17/Face-Recognition-Service

---

## Contents

1. [Scope and requirements](#1-scope-and-requirements)
2. [Architecture](#2-architecture)
3. [Request flows](#3-request-flows)
4. [Face pipeline (enrollment and verification)](#4-face-pipeline-enrollment-and-verification)
5. [Liveness detection in depth](#5-liveness-detection-in-depth)
6. [Data model](#6-data-model)
7. [API reference](#7-api-reference)
8. [Browser pages](#8-browser-pages)
9. [Testing](#9-testing)
10. [Deployment and configuration](#10-deployment-and-configuration)
11. [Performance](#11-performance)
12. [Security, privacy and limitations](#12-security-privacy-and-limitations)
13. [Change history](#13-change-history)
14. [Code map](#14-code-map)

---

## 1. Scope and requirements

The FRD asks for a service that any application can call to:

| FRD section | Requirement | Where it is implemented |
|---|---|---|
| 5–7 | Enroll a face: capture, validate (one face, quality, position), store a face template | `POST /enrollments`, `face_service.generate_face_template` |
| 8 | Verify a captured face against an enrollment, by person id or enrollment id | `POST /verifications`, `face_service.compare_faces` |
| 9 | Two-blink liveness check before verification; `LIVENESS_FAILED` if it fails | `/liveness/*`, `liveness_service.py` |
| 10, 17 | Specific statuses for every failure (`NO_FACE_FOUND`, `MULTIPLE_FACES`, …) | `models/enums.py`, `FaceValidationError` |
| 11 | Verification in 2–3 s (max 4 s, 95% of requests) | measured in `verify_live.html`; comparison takes ~0.3 s locally |
| 12–14 | Verification records, result and history endpoints | `verifications` collection, `GET /verifications/...` |
| 15 | Audit trail of enrollment and verification events | `audit_service.log_event`, `audit_logs` collection |
| 16 | Endpoints for enrollment, verification, audit and monitoring | `app/api/*` |
| 18 | Records kept permanently; images not stored | only embeddings are stored; delete is a soft delete |
| 22 | Reusable, no application-specific dependency | REST + JSON + base64 images; separate `/public/verify` contract |

**Out of scope (FRD §19):** advanced anti-spoofing, behavioural biometrics, multi-factor authentication,
continuous monitoring and duplicate-enrollment detection. A light screen/photo replay heuristic is included
anyway (section 4.4).

**Technology decisions.** The FRD's tech-stack document proposed SQLite/PostgreSQL with SQLAlchemy. The
employer asked for MongoDB instead, so the service uses synchronous PyMongo with plain document-builder
functions and no ORM. `face_recognition` (dlib, 128-d embeddings) was chosen over InsightFace/ArcFace for
simplicity at this scope.

---

## 2. Architecture

```mermaid
flowchart LR
    UI["Browser pages<br/>enroll · verify_live · public_verify · viewers"] -->|REST + base64 JPEG| API
    EXT["External app<br/>(attendance / HR)"] -->|POST /public/verify| API
    subgraph API["FastAPI service (one process)"]
        R["Routers<br/>enrollments · verifications · liveness · public · audit · monitoring"]
        FS["face_service<br/>quality, detection, distance, replay check,<br/>128-d embedding, matching"]
        LS["liveness_service<br/>face tracking, EAR, BlinkDetector,<br/>LivenessSession"]
        AS["audit_service"]
        MEM[("In-memory liveness sessions")]
        R --> FS
        R --> LS
        R --> AS
        LS --- MEM
    end
    API --> DB[("MongoDB<br/>enrollments · verifications · audit_logs")]
```

**Layers.**

- `app/api/` holds the routers. They handle HTTP, validation (Pydantic) and status mapping.
- `app/services/` holds the computer-vision and business logic. It has no knowledge of HTTP.
- `app/models/` holds document builders (factory functions returning dicts) and enums.
- `app/schemas/` holds the Pydantic request and response models. Their shapes follow FRD §21.
- `app/db/session.py` holds the MongoDB client, collections and indexes.
- `web/` holds the static HTML/JS pages. The API serves them at `/`, mounted after the API routes, so
  every route takes precedence.

**Process model.** Liveness sessions live in a dictionary in the server process. The service therefore runs as
**one Uvicorn worker**, and a session is lost if the process restarts. Redis is the upgrade path for
horizontal scaling.

---

## 3. Request flows

### 3.1 Enrollment

```
client ── POST /enrollments {personId, personName, organizationId?, image(base64)}
  1. decode base64 → RGB array               (INVALID_IMAGE on failure)
  2. resize to ≤ 800 px wide
  3. quality: ≥ 200 px, Laplacian variance ≥ 50 (blur), grey std ≥ 15 (contrast)   (LOW_QUALITY_IMAGE)
  4. detect exactly one face                  (NO_FACE_FOUND / MULTIPLE_FACES)
  5. distance: face box 4%–75% of frame, not touching the edge   (FACE_TOO_FAR / FACE_TOO_CLOSE)
  6. replay check (2 of 4 signals)            (SPOOF_DETECTED)
  7. 128-d embedding + capture metadata (luminance, yaw, roll, shadow score)
  8. insert enrollment document (status ENROLLED), audit ENROLLMENT_CREATED
  → {success, enrollmentId, status, message}
```

On failure the response is `success: false` and `status: FAILED`, and the message names the reason.

### 3.2 Live verification (two-blink liveness, then face match)

```mermaid
sequenceDiagram
    participant B as Browser (liveness-client.js)
    participant S as Service
    B->>S: POST /liveness/start
    S-->>B: sessionId, blinksRequired=2, timeLimitSeconds
    loop until PASSED / TIMEOUT / SPOOF_DETECTED
        Note over B: capture 640-px frames at ~12 fps into a queue
        B->>S: POST /liveness/frame {images[], timestamps[]}
        S-->>B: status, blinkCount, eyeOpenness, message
    end
    B->>S: POST /verifications {personId, sessionId, image}
    Note over S: session must be PASSED (then it is consumed),<br/>then the face pipeline and comparison
    S-->>B: VERIFIED / FAILED / ... + confidenceScore
```

### 3.3 Public punch-in API

`POST /public/verify {personId, sessionId, image}` returns a fixed contract for external systems:
`personId, enrollmentId, isEnrolled, verificationStatus, canPunchIn, verificationId, timestamp, message`.
`canPunchIn` is `true` only when the person is enrolled, the liveness session has passed, and the face matches.
Unlike `/verifications`, a `sessionId` is mandatory here.

---

## 4. Face pipeline (enrollment and verification)

All in `app/services/face_service.py`.

### 4.1 Decoding and resizing

Images arrive as base64 strings and are decoded with Pillow into RGB numpy arrays. Frames wider than 800 px
are downscaled. On a 1080p frame a normally positioned face is small, and dlib's HOG detector misses small
faces more often.

### 4.2 Detection and its safety guards

`face_recognition.face_locations(image, number_of_times_to_upsample=1)` runs dlib's HOG + linear-SVM
detector. Two guards protect the native code:

- **More than 10 "faces" means NO_FACE_FOUND.** Corrupted or empty frames can make dlib return hundreds of
  boxes. During the internship this caused hard crashes of the whole process: no Python traceback, because
  the failure is inside dlib's C++ code.
- **Boxes under 1% of the image area are discarded** as detector noise.

### 4.3 Distance check

The face box must cover 4%–75% of the frame and stay at least 5 px from every edge. Outside this range,
landmarks and embeddings become unreliable, so the user is told to move closer or further away.

### 4.4 Screen/photo replay heuristic

The check measures four signals on the face region and rejects only when **two or more** fail. Webcam JPEG
compression alone can trip one signal.

| Signal | Measure | Fails when |
|---|---|---|
| Texture | variance of the Laplacian | < 25 (too smooth, like a print or screen) |
| Edge density | share of Canny edge pixels | > 0.45 (screen pixel grid) |
| Colour temperature | mean blue / mean red | > 1.25 (bluish screen light) |
| Frequency | FFT peak / mean magnitude (DC removed) | > 400 (periodic moiré patterns) |

This is a heuristic, not a trained anti-spoofing model (see section 12).

### 4.5 Embedding and matching

`face_recognition.face_encodings` runs dlib's ResNet face-recognition model. The model is reported at 99.38%
on the LFW benchmark, and it maps a face to a **128-dimensional vector**. Faces of the same person lie close
together in this space.

- `distance = ‖e_enrolled − e_captured‖₂` (Euclidean)
- `is_match = distance ≤ 0.6` (the library's recommended threshold)
- `confidenceScore = max(0, 1 − distance)`, so a match needs a confidence of at least 0.40

The threshold of 0.6 is deliberately lenient for a demo; 0.5 would be stricter and is more defensible in
production. A lower threshold means fewer false accepts and more false rejects.

### 4.6 Capture metadata

Enrollment also stores:
- luminance (mean grey level);
- face roll (angle of the line between the eye centres);
- approximate yaw (nose offset from the eye midpoint);
- a shadow score (left/right brightness difference).

These are kept for quality auditing.

---

## 5. Liveness detection in depth

Files:
- `app/services/liveness_service.py` (logic);
- `app/api/liveness.py` (sessions and HTTP);
- `web/liveness-client.js` (capture and upload).

### 5.1 The eye aspect ratio (EAR)

dlib's 68-point landmark model gives six points around each eye: p1 and p4 are the corners, p2 and p3 are on
the upper lid, p6 and p5 on the lower lid. Soukupová and Čech (2016) define:

```
        |p2 − p6| + |p3 − p5|
EAR = ─────────────────────────
             2 · |p1 − p4|
```

It is about 0.2–0.35 for open eyes and drops towards 0.05–0.15 when the lids close. Because it is a ratio, it
does not depend on the face's distance from the camera. The service uses the mean of both eyes.

### 5.2 Capture and transport (browser)

`LivenessRun` in `web/liveness-client.js` runs two independent loops:

1. **Producer.** Every 83 ms (about 12 fps), it draws the video onto a canvas 640 px wide and encodes a JPEG
   at quality 0.7 (about 21 KB). The frame and its `performance.now()` timestamp go into a queue of at most
   48 frames.
2. **Uploader.** Whenever the queue is not empty and no request is in flight, it sends up to 16 queued frames,
   oldest first, to `POST /liveness/frame` as `{sessionId, images[], timestamps[]}`.

A slow network or server therefore never lowers the sampling rate; frames just travel in bigger batches.
The page shows the server's message, a blink counter (●●) and an eye-openness bar.

### 5.3 Server processing per batch

For each batch, `LivenessSession.process_frames`:

1. **Checks the time limit.** It is measured on the server clock from the first frame received:
   `LIVENESS_TIMEOUT_SECONDS`, default 15. Past it, the status is `TIMEOUT`.
2. **Builds the time axis.** It uses the client timestamps when they are increasing and plausible: no faster
   than 60 fps, and not running ahead of the server clock. Otherwise it spreads the frames evenly on the
   server clock. Timestamps are only used to measure how long a blink lasted.
3. **Analyses each frame:**
   - Rejects frames smaller than 200 px. They never reach dlib.
   - **Face box, first frame of the batch.** Detection runs on a contrast-enhanced (CLAHE), **half-size**
     copy, which is about 4× cheaper. If that finds nothing, it falls back to full size. The largest
     plausible face is used, with the same noise and >10-box guards as section 4.2.
   - **Face box, following frames.** The batch's box is reused. If the landmark centre (chin + nose bridge)
     drifts more than 12% of the face width, the next frame detects again. A fixed box gave steadier
     landmarks than one that followed every frame's noise.
   - **Landmarks with sub-pixel precision.** The face crop (plus a 25% margin) is enlarged so that the face
     is about 300 px wide (factor 1–4×, bicubic). The landmark model runs on the enlarged crop, and the
     points are scaled back as floats. Dark crops get a global brightness stretch. CLAHE is *not* used
     here, because it amplifies sensor noise.
   - **Distance check** (section 4.3). An issue is reported only when the same issue appears on two
     consecutive frames (debounce against box jitter).
   - **Replay check** (section 4.4), at most every 0.7 s. `SPOOF_DETECTED` needs two consecutive failed
     checks.
   - **EAR**, then `BlinkDetector.update(ear, t)`.
4. **Status.** The status is `PASSED` as soon as two blinks are counted. Otherwise it is the last frame's
   status (`IN_PROGRESS`, `FACE_NOT_FOUND`, `FACE_TOO_FAR`, `FACE_TOO_CLOSE`).

**Why the crop is enlarged.** dlib returns landmark coordinates as whole pixels. In a 640-px webcam frame an
open eye is only 4–6 px tall, so one pixel of rounding moves EAR by 20% or more, as much as a real blink.
Measured on the same frames:

| Landmark method | EAR std (open eyes) |
|---|---|
| Original frame | 0.019 |
| Crop enlarged to ~300 px | 0.012 |
| Enlarged + CLAHE | 0.025 |

### 5.4 BlinkDetector: personal baseline state machine

```mermaid
stateDiagram-v2
    [*] --> Calibrating
    Calibrating --> Open: 3 samples collected
    Open --> Open: EAR ≥ 0.80 × baseline (sample added to baseline)
    Open --> Closed: EAR < 0.80 × baseline
    Closed --> Open: EAR ≥ 0.88 × baseline<br/>blink counted if lasted ≤ 0.8 s<br/>and min EAR ≤ 0.72 × baseline
    Closed --> Open: closed > 1.6 s → baseline restarts at current level
    Closed --> Open: gap > 0.6 s between frames → closure discarded
```

- **Baseline.** The median of the last 24 open-state EAR samples, about 2 s. Samples taken while the eyes are
  closed are not added, so blinks never pull the baseline down.
- **Why personal.** The first version used a fixed rule: EAR < 0.25 means closed. A smiling webcam test photo
  has an open-eye EAR of **0.21**. Under that rule the eyes always looked closed, so the eyes never
  "reopened" and no blink was ever counted. Eye shape, glasses, smiling and camera angle all shift the
  open-eye EAR.
- **Three thresholds (hysteresis).**
  - Entering the closed state at 80% catches the start of a blink.
  - Requiring a minimum of 72% rejects small dips: open-eye frames stay above 87% of the median in testing,
    and a real blink goes to 30–50%.
  - Reopening at 88% avoids flicker.
- **Robustness rules.**
  - A closure longer than 0.8 s is not a blink.
  - After 1.6 s the closure is abandoned, and the baseline restarts from the current level. This handles
    looking down, eyes shut, or new lighting; it re-learns within a few frames.
  - Blinks must be at least 0.12 s apart.

| Parameter | Value | Constant |
|---|---|---|
| Blinks required | 2 | `BLINKS_REQUIRED` |
| Time limit | 15 s (env) | `MAX_LIVENESS_SECONDS` |
| Close / depth / reopen ratios | 0.80 / 0.72 / 0.88 | `CLOSE_RATIO`, `CLOSED_RATIO`, `REOPEN_RATIO` |
| Max blink duration | 0.8 s | `MAX_BLINK_SECONDS` |
| Baseline | median of 24 samples | `BASELINE_WINDOW`, `BASELINE_PERCENTILE` |
| Landmark face width | 300 px | `LANDMARK_FACE_WIDTH` |
| Re-detect drift | 12% of face width | `REDETECT_DRIFT` |
| Replay check interval / confirmations | 0.7 s / 2 | `SPOOF_CHECK_INTERVAL_SECONDS`, `SPOOF_CONFIRMATIONS` |

### 5.5 Session lifecycle

- `POST /liveness/start` creates a session with a 16-hex-character id. Sessions older than **10 minutes** are
  purged at each start.
- When a batch reaches `PASSED`, the id is recorded in `_passed_sessions` immediately. A verification request
  sent right after the last frame response therefore always sees the result.
- A passed session is valid for one verification within **2 minutes**. `/verifications` and `/public/verify`
  call `clear_session` whether the check succeeds or not, so a liveness result cannot be replayed.
- Each session has a lock, so two concurrent requests for the same session cannot interleave frames.

---

## 6. Data model

MongoDB database `face_service` (`DB_NAME`). Ids are generated in the application: `ENR…`, `VER…`, `AUD…`
plus 8 uppercase hex characters.

**enrollments**

| Field | Type | Notes |
|---|---|---|
| enrollmentId | string | unique index |
| personId | string | index; used to look up the enrollment at verification |
| personName | string | |
| organizationId | string, optional | digits only (validated with `str.isdigit()` to keep leading zeros) |
| faceTemplate | array of 128 floats | stored natively, not as a JSON string |
| enrollmentStatus | string | ENROLLED, PENDING, DISABLED, DELETED, FAILED |
| enrolledOn, lastUpdatedOn | datetime (UTC) | `enrolledOn` carries the TTL index in the demo |
| enrolledBy | string | the person id (would be the admin's id with authentication) |
| luminance, faceAngleYaw, faceAngleRoll, shadowScore | float | capture metadata |

**verifications**: verificationId (unique), enrollmentId (index), personId (index), verificationStatus,
confidenceScore, failureReason, verificationTimestamp, deviceInformation, locationInformation.

**audit_logs**: auditId (unique), eventType, personId (index), timestamp, actionDetails, performedBy.

Event types:
- enrollment: `ENROLLMENT_CREATED`, `_UPDATED`, `_DISABLED`, `_DELETED`;
- verification: `VERIFICATION_ATTEMPTED`, `_SUCCESSFUL`, `_FAILED`, `_REJECTED`.

**Indexes instead of foreign keys.** MongoDB has no foreign keys. Unique indexes on the ids, and lookup
indexes on `personId` and `enrollmentId`, give the uniqueness and lookup speed that SQL keys would provide.
`enrollmentId` in a verification is a manual reference.

**TTL (public demo).** When `DATA_RETENTION_HOURS` is set, `create_indexes()` adds TTL indexes on
`enrolledOn`, `verificationTimestamp` and `timestamp`. MongoDB then deletes demo records automatically
(after 24 h on the live site).

**Images are never stored**, only embeddings (FRD §18).

---

## 7. API reference

Swagger UI at `/docs`. All bodies are JSON, and images are base64 JPEG/PNG strings without a `data:` prefix.

| Method | Path | Body → response |
|---|---|---|
| POST | `/enrollments` | `{personId, personName, organizationId?, image}` → `{success, enrollmentId, status, message}` |
| GET | `/enrollments/all` | → list of enrollment records (includes templates; demo viewer only) |
| GET | `/enrollments/{id}` | → enrollment record |
| GET | `/enrollments/{id}/status` | → `{personId, enrollmentId, status}` |
| PUT | `/enrollments/{id}` | `{personName?, organizationId?, image?}` → updated record (new image = new template) |
| DELETE | `/enrollments/{id}` | → `{success, message}` (soft delete: status DELETED) |
| POST | `/verifications` | `{personId or enrollmentId, sessionId?, image}` → `{verificationId, status, confidenceScore, failureReason, timestamp}` |
| GET | `/verifications/{id}` | → verification record |
| GET | `/verifications/history/{personId}` | → list |
| POST | `/liveness/start` | → `{sessionId, status, instruction, blinksRequired, timeLimitSeconds}` |
| POST | `/liveness/frame` | `{sessionId, images[] + timestamps[]}` or `{sessionId, image}` → `{sessionId, status, blinkCount, blinksRequired, framesProcessed, eyeOpenness, message}` |
| POST | `/public/verify` | `{personId, sessionId, image}` → punch-in contract (section 3.3) |
| GET | `/audit/all` | → all audit events, newest first |
| GET | `/audit/enrollment/{personId}` · `/audit/verification/{personId}` | → filtered events |
| GET | `/monitoring/status` · `/monitoring/availability` | → `{service, status: "UP"}` · `{available: true}` |

Limits and errors on `/liveness/frame`:
- at most 20 frames per request;
- 422 when no image is sent;
- 404 for an unknown or expired session;
- unreadable frames inside a batch are skipped.

Example batch request:

```json
{
  "sessionId": "3f9c0a1b2d4e5f60",
  "images": ["/9j/4AAQ...", "/9j/4AAQ..."],
  "timestamps": [10233.4, 10316.9]
}
```

Example response while in progress:

```json
{"sessionId": "3f9c0a1b2d4e5f60", "status": "IN_PROGRESS", "blinkCount": 1,
 "blinksRequired": 2, "framesProcessed": 31, "eyeOpenness": 0.97,
 "message": "Blink twice (1/2 detected)"}
```

---

## 8. Browser pages

| Page | Purpose |
|---|---|
| `index.html` | Start page with links |
| `enroll.html` | Enrollment from the webcam or an uploaded photo |
| `verify_live.html` | Type a person id → liveness starts automatically → verification runs automatically after PASSED; shows status, confidence bar and verification time against the FRD target |
| `public_verify.html` | Same flow against `/public/verify`; shows the punch-in result and the raw JSON |
| `view_enrollments.html`, `view_audit.html` | Viewers for stored records and the audit log |
| `liveness-client.js` | Shared capture/upload client and blink meter used by both camera pages |

Changing the person id cancels the running liveness session and starts a new one after an 800 ms pause.
Camera frames are only captured once the video has real dimensions. A 0×0 frame once crashed dlib.

---

## 9. Testing

`pytest`: 26 tests. The API tests use `mongomock` (an in-memory MongoDB), so no database server is needed.

| File | What it covers |
|---|---|
| `tests/test_blink_detector.py` (10) | Blink state machine on synthetic EAR signals: normal blinks, a person with open-eye EAR 0.21 (regression for the fixed-threshold bug), single-frame blinks at 8 fps, 20 s of noise (no blinks), a slow 20% drop like a smile (no blinks), eyes held shut 3 s (not a blink, then recovers), a lasting posture change, a frame gap during a closure, the openness value |
| `tests/test_liveness_pipeline.py` (8) | Real images through dlib: closed eyes are simulated by painting the eyelids (skin colour plus a lash line) onto a webcam photo, with ±1–3 px head movement and sensor noise. Two blinks in one batch or split across batches pass; 48 open-eye frames give no blink; works without client timestamps; blank frame → FACE_NOT_FOUND; timeout; 12 frames analysed in < 0.6 s |
| `tests/test_api.py` (8) | Batch and single-frame requests, progress reporting, 422/404 cases, the liveness gate on `/verifications` (no blinks → LIVENESS_FAILED, passed → VERIFIED, replay → LIVENESS_FAILED), `/public/verify` approval, expiry of a passed session |
| `tests/smoke_test.py` | Script against a running service: enroll, verify, unknown person → NOT_ENROLLED, delete |

**CI** (`.github/workflows/ci.yml`):
1. job 1 runs pytest on Python 3.11;
2. job 2 builds the Docker image, starts it next to a MongoDB 7 service container, and runs the smoke test.

**Robustness measurements** (painted blinks, real dlib pipeline):

| Scenario | Result |
|---|---|
| 50 s of open eyes with ±3 px movement | **0 false blinks** |
| Two-frame blinks | 30/30 detected |
| Single-frame blinks | 27/30 (the painted lid is shallower than a real blink) |
| JPEG quality 70 (what the browser sends) | 0 false blinks in 40 s |

**Browser end-to-end check.** Headless Chrome was given a fake webcam: a video file of the test photo
blinking at 2.5 s and 4.2 s. On `verify_live.html` it showed 1/2 at 2.7 s and PASSED at 4.4 s, then VERIFIED
(confidence 0.90, verification 0.33 s). On `public_verify.html` it showed PUNCH-IN APPROVED. A fake camera
that never blinks ended in TIMEOUT with 0/2.

---

## 10. Deployment and configuration

- **Docker.** `python:3.11-slim`, `dlib-bin` (prebuilt dlib, avoiding a 10-minute compile),
  `face_recognition` installed with `--no-deps`, and headless OpenCV. It runs
  `uvicorn app.main:app --host 0.0.0.0 --port $PORT` with one worker.
- **Render.** A free web service from `render.yaml`, region Singapore, health check `/monitoring/status`.
  Every push to `main` redeploys. A free instance sleeps after inactivity; the first request then takes
  about a minute.
- **MongoDB Atlas.** A free M0 cluster. `MONGO_URI` is set as a secret in Render only, never in the
  repository.

| Variable | Default | Meaning |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection string |
| `DB_NAME` | `face_service` | database name |
| `DATA_RETENTION_HOURS` | `0` (keep) | TTL deletion of records (24 on the demo) |
| `LIVENESS_TIMEOUT_SECONDS` | `15` | time allowed for two blinks (FRD: 5) |

**Local run.**
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt   # Windows: if dlib fails to build, use dlib-bin
uvicorn app.main:app --reload     # needs MongoDB on localhost:27017
```

---

## 11. Performance

Measured on a laptop CPU unless stated otherwise.

| Step | Time |
|---|---|
| HOG detection, 640-px frame, upsample 1 | 86 ms |
| HOG detection, half-size frame (as used per batch) | ~20 ms |
| 68-point landmarks for a given box | ~1 ms (~3 ms with crop enlargement) |
| Liveness: one 12-frame batch (1 s of video), decode + analyse | ~85 ms |
| Face comparison request (`/verifications`) | ~0.3 s |
| Old design on the free server: one frame per request | 0.6–1.6 s per frame |

The free Render instance is several times slower than a laptop. The batched design still processes a second
of video in well under a second there. The old design could only analyse about one frame per second.

---

## 12. Security, privacy and limitations

Known limitations, deliberate for an internship demo (FRD §3: "enterprise-grade biometric security controls
are not required"):

- **No authentication or rate limiting.** Any client can call every endpoint; CORS allows all origins. In
  production: API keys or JWT, per-client rate limits, restricted CORS.
- **`/verifications` accepts requests without `sessionId`.** Liveness is then skipped. This is useful for
  testing; `/public/verify` always requires it.
- **Liveness is a blink check, not full anti-spoofing.**
  - A replayed video of the person blinking can pass, if it beats the heuristic replay check.
  - The verification photo is a separate capture after liveness.
  - Production would use a trained presentation-attack-detection model (e.g. MiniFASNet) and bind the
    verification image to the liveness frames.
- **`/enrollments/all` returns face templates.** That is for the demo viewer; a production API would never
  expose embeddings.
- **Updating an enrollment's photo** does not re-verify the person first.
- **Lookup by `personId`** uses the first matching document. If a person has a soft-deleted and a new
  enrollment, the old one can be found first.
- **In-memory sessions:** a single worker, lost on restart. Redis is the upgrade.
- **Accuracy limits of dlib's HOG detector** in dim or backlit light and at large angles. InsightFace/ArcFace
  (512-d) is the identified upgrade.
- **Testing used painted eyelids on one person's photo.** Blink reliability should be confirmed with more
  real users, lighting conditions, glasses and skin tones.

**Privacy.**
- Only embeddings are stored, never images.
- The public demo deletes all records after 24 h.
- A face embedding is biometric data, so a real deployment needs consent, retention rules and encryption
  at rest.

---

## 13. Change history

| Version | Change |
|---|---|
| v1.0 (internship, Jul 2026) | All FRD features. Crash fix: >10-face guard and 200-px frame floor, camera-ready check. "Too far" vs "not found" fix: noise filter 1% → 0.15%. Distance debounce. Frame interval 300 → 150 ms. CLAHE for dim light |
| Deployment (Dec 2026) | Docker image, Render + Atlas, web pages served by the API, CI smoke test, 24-h TTL for demo data |
| Liveness v2 (Dec 2026) | Blinks were often missed. **Causes:** (1) one frame per request with full detection each time meant ~1 analysed frame per second on the server; (2) the fixed 0.25 EAR threshold failed for faces with low open-eye EAR (0.21 measured). **Changes:** ~12 fps batched capture; detect once per batch on a half-size frame; sub-pixel landmarks from an enlarged crop; personal-baseline BlinkDetector with hysteresis; single-use, expiring sessions; configurable time limit; 26-test pytest suite; CI test job |

---

## 14. Code map

```
app/
  main.py                    FastAPI app, CORS, routers, static pages, index creation
  api/enrollment.py          enrollment CRUD (soft delete), template regeneration on photo update
  api/verification.py        /verifications: liveness gate, compare_faces, records + audit
  api/liveness.py            session registry, /liveness/start, /liveness/frame, single-use passed sessions
  api/public.py              /public/verify punch-in contract
  api/audit.py, monitoring.py
  services/face_service.py   decode, resize, quality, detect_single_face, distance, check_spoof,
                             embedding, compare_faces, capture metadata
  services/liveness_service.py  eye_aspect_ratio, BlinkDetector, LivenessSession
  services/audit_service.py  log_event
  models/                    document builders + enums
  schemas/                   Pydantic models
  db/session.py              MongoClient, collections, indexes, TTL
web/                         pages + liveness-client.js
tests/                       pytest suite + smoke_test.py
Dockerfile, render.yaml, requirements*.txt, .github/workflows/ci.yml
```
