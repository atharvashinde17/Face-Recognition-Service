# Face Recognition Service

[![CI](https://github.com/atharvashinde17/Face-Recognition-Service/actions/workflows/ci.yml/badge.svg)](https://github.com/atharvashinde17/Face-Recognition-Service/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![MongoDB](https://img.shields.io/badge/MongoDB-PyMongo%204.9-47A248?logo=mongodb&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white)

A reusable REST service for **face enrollment, face verification, blink-based liveness detection and audit
tracking**, built with FastAPI, `face_recognition` (dlib) and MongoDB. Other applications, such as an
attendance or HR system, can call it to confirm that the person in front of the camera is a live, enrolled person
before letting them punch in.

**Live demo: https://face-recognition-service-zouj.onrender.com** (enroll with your webcam, then verify with the blink check; API docs at [/docs](https://face-recognition-service-zouj.onrender.com/docs)). It runs on a free server, so the first request after a quiet period can take about a minute; demo records are deleted after 24 hours.

## Features

- **Face enrollment.** Validates the photo, then stores a 128-dimensional dlib face embedding
  (`faceTemplate`) per person in MongoDB. Enrollments can be updated, disabled or deleted.
- **Face verification.** Compares a new photo against the stored template by face distance
  (match threshold 0.6) and records every attempt.
- **Image and face quality checks**, each returned as a specific status instead of a generic error:
  - no face, or more than one face;
  - image too small or unreadable;
  - face too far from the camera (under 4% of the frame) or too close (over 75%).
- **Liveness detection (two blinks).** The browser captures about 12 frames per second and sends them in small
  batches. For every frame the service measures the eye aspect ratio (EAR) from dlib's facial landmarks, and a
  blink state machine counts a blink when EAR drops well below the person's own open-eye level and recovers
  within 0.8 s. Two blinks within the time limit (15 s by default, configurable) pass, so a printed photo cannot. See
  [How blink detection works](#how-blink-detection-works).
- **Screen and video replay checks.** Texture-variance and edge-density heuristics on the face region flag
  photos held up on a phone or monitor. Two or more signals must fail together, which keeps false rejections
  of real faces low.
- **Public punch-in API.** `POST /public/verify` combines a passed liveness session and face verification into
  one stable response (`isEnrolled`, `verificationStatus`, `canPunchIn`, `verificationId`) for third-party apps.
- **Audit trail.** Every enrollment and verification event (created, updated, disabled, deleted, attempted,
  successful, failed, rejected) is written to an audit log that can be queried per person.
- **Monitoring endpoints** for service status and availability.
- **Browser pages** for testing the whole flow with a webcam: enrollment, live verification with the blink check,
  the public punch-in API, and viewers for enrollments and the audit log.

## Architecture

```mermaid
flowchart LR
    UI["Browser pages<br/>(enroll, verify_live, public_verify, viewers)"] -->|REST + base64 images| API
    EXT["External app<br/>(e.g. attendance system)"] -->|POST /public/verify| API
    subgraph API["FastAPI service"]
        R["Routers<br/>enrollments · verifications · liveness · public · audit · monitoring"]
        FS["face_service<br/>detection, quality, distance, spoof checks, 128-d embedding, matching"]
        LS["liveness_service<br/>EAR blink state machine"]
        AS["audit_service"]
        R --> FS
        R --> LS
        R --> AS
    end
    API --> DB[("MongoDB<br/>enrollments · verifications · audit_logs")]
```

**Verification flow** used by the punch-in API:
1. The client starts a liveness session (`POST /liveness/start`).
2. It streams webcam frames in batches (`POST /liveness/frame`) until the person has blinked twice. The session is then `PASSED`, and it can be used for one verification within 2 minutes.
3. The client sends a photo with the passed session id to `POST /public/verify`.
4. The service checks quality and spoofing, extracts the face embedding and compares it with the stored template.
5. It returns `canPunchIn = true` only when the status is `VERIFIED`, and logs the attempt to the audit trail.

## API

Interactive documentation (Swagger UI) is generated automatically at **http://127.0.0.1:8000/docs**.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/enrollments` | Enroll a person from a photo |
| GET | `/enrollments/all` | List all enrollments |
| GET | `/enrollments/{enrollment_id}` | Get one enrollment |
| GET | `/enrollments/{enrollment_id}/status` | Get enrollment status |
| PUT | `/enrollments/{enrollment_id}` | Update an enrollment (e.g. new photo, disable) |
| DELETE | `/enrollments/{enrollment_id}` | Delete an enrollment |
| POST | `/verifications` | Verify a photo against a person's enrollment |
| GET | `/verifications/{verification_id}` | Get one verification record |
| GET | `/verifications/history/{person_id}` | Verification history of a person |
| POST | `/liveness/start` | Start a blink-liveness session |
| POST | `/liveness/frame` | Send webcam frames to a liveness session (`images` + `timestamps` batch, or one `image`) |
| POST | `/public/verify` | Punch-in check for external apps (liveness + face verification) |
| GET | `/audit/all` | All audit events |
| GET | `/audit/enrollment/{person_id}` | Enrollment audit events of a person |
| GET | `/audit/verification/{person_id}` | Verification audit events of a person |
| GET | `/monitoring/status` | Service status |
| GET | `/monitoring/availability` | Service availability |

**Status values**

| Enum | Values |
|---|---|
| EnrollmentStatus | `ENROLLED`, `PENDING`, `DISABLED`, `DELETED`, `FAILED` |
| VerificationStatus | `VERIFIED`, `FAILED`, `NOT_ENROLLED`, `NO_FACE_FOUND`, `MULTIPLE_FACES`, `LOW_QUALITY_IMAGE`, `INVALID_IMAGE`, `LIVENESS_FAILED`, `FACE_TOO_FAR`, `FACE_TOO_CLOSE`, `SPOOF_DETECTED`, `SYSTEM_ERROR` |
| LivenessStatus | `PENDING`, `IN_PROGRESS`, `PASSED`, `FAILED`, `FACE_NOT_FOUND`, `TIMEOUT`, `FACE_TOO_FAR`, `FACE_TOO_CLOSE`, `SPOOF_DETECTED` |

## Tech stack

| Area | Technology |
|---|---|
| API | FastAPI, Uvicorn, Pydantic v2 |
| Face recognition | `face_recognition` (dlib ResNet 128-d embeddings, 68-point landmarks) |
| Image processing | OpenCV, NumPy, Pillow, SciPy |
| Database | MongoDB (PyMongo) with indexes on enrollment, verification and audit ids |
| Front end | Plain HTML and JavaScript pages using the browser webcam API |
| Deployment | Docker, Render, MongoDB Atlas, GitHub Actions CI |

## Getting started

### 1. Install and start MongoDB

- **Windows:** install MongoDB Community Server from mongodb.com and run it as a service.
- **macOS:** `brew tap mongodb/brew && brew install mongodb-community && brew services start mongodb-community`
- **Linux (Ubuntu/Debian):** install from MongoDB's official apt repository, then `sudo systemctl start mongod`

The service connects to `mongodb://localhost:27017`, database `face_service` (see `app/db/session.py`).

### 2. Create the Python environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`dlib` needs CMake to build: `brew install cmake` on macOS, `sudo apt-get install cmake` on Linux. On Windows, if
pip fails, install it with conda (`conda install -c conda-forge dlib`).

### 3. Run the service

```bash
uvicorn app.main:app --reload
```

The API is at http://127.0.0.1:8000 and the docs are at http://127.0.0.1:8000/docs. The MongoDB indexes are
created automatically at startup.

### 4. Try it in the browser

With the service running, open **http://127.0.0.1:8000/**. The service also serves the web pages (from `web/`):

| Page | What it does |
|---|---|
| `index.html` | Start page with links to every tool |
| `enroll.html` | Enroll a person from the webcam or a photo |
| `verify_live.html` | Live verification with the two-blink liveness check |
| `public_verify.html` | Test the public punch-in API end to end |
| `view_enrollments.html` | Browse all enrollments |
| `view_audit.html` | Browse the audit log |

Sample images for testing are included (`test_photo_1.jpg`, `test_photo_2.jpg`, `test_photo_3.jpeg`).

### 5. Tests

```bash
pip install mongomock==4.3.0
pytest
```

26 tests, no database server needed (the API tests use mongomock, an in-memory MongoDB):

- `tests/test_blink_detector.py`: the blink state machine on synthetic EAR signals (normal blinks, a person
  whose open-eye EAR is only 0.21, single-frame blinks, noise, a smile, eyes held shut, posture changes).
- `tests/test_liveness_pipeline.py`: the full pipeline on real images through dlib. Closed eyes are simulated by
  painting the eyelids on a webcam photo; also checks that 12 frames are analysed well within one second.
- `tests/test_api.py`: liveness sessions, the liveness gate on `/verifications` and `/public/verify`, single use
  and expiry of a passed session.

`python tests/smoke_test.py http://127.0.0.1:8000 test_photo_3.jpeg` is an end-to-end check against a running
service: it enrolls a sample photo, verifies it, checks that an unknown person is rejected, and deletes the test
enrollment. GitHub Actions runs pytest, then builds the Docker image and runs the smoke test against a real
MongoDB, on every push.

## Deployment

The [live demo](https://face-recognition-service-zouj.onrender.com) runs on **Render** (free web service, Docker) with a free **MongoDB Atlas** cluster.

- `Dockerfile`: Python 3.11 image with a prebuilt dlib (`dlib-bin`) and headless OpenCV
  (`requirements-deploy.txt`). It listens on `$PORT`. The service uses about 250 MB of RAM.
- `render.yaml`: Render Blueprint. In Render, choose **New → Blueprint**, pick this repository, and paste the
  Atlas connection string when asked for `MONGO_URI`.
- Configuration through environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection string |
| `DB_NAME` | `face_service` | Database name |
| `DATA_RETENTION_HOURS` | `0` (keep forever) | If set, MongoDB TTL indexes delete records this many hours after creation (24 in the public demo) |
| `LIVENESS_TIMEOUT_SECONDS` | `15` | Time allowed for the two blinks, from the first frame (the FRD specifies 5) |

To run the container anywhere: `docker build -t face-service . && docker run -p 8000:8000 -e MONGO_URI=... face-service`.

## Project structure

```
face-recognition-service/
├── app/
│   ├── main.py                  # FastAPI app, CORS, router registration, index creation
│   ├── api/                     # Route handlers
│   │   ├── enrollment.py        # enrollment CRUD
│   │   ├── verification.py      # face verification and history
│   │   ├── liveness.py          # liveness sessions (start, frame)
│   │   ├── public.py            # public punch-in API for external apps
│   │   ├── audit.py             # audit queries
│   │   └── monitoring.py        # status and availability
│   ├── services/                # Business logic, kept separate from routes
│   │   ├── face_service.py      # detection, quality/distance/spoof checks, embeddings, matching
│   │   ├── liveness_service.py  # eye-aspect-ratio blink state machine
│   │   └── audit_service.py     # writes audit events
│   ├── models/                  # MongoDB document builders and status enums
│   ├── schemas/                 # Pydantic request/response models
│   └── db/session.py            # MongoDB client, collections and indexes
├── web/                         # Browser pages (served at /): enrollment, live verification, viewers
├── web/liveness-client.js       # Shared camera capture + batched upload for the liveness check
├── tests/                       # pytest suite (blink logic, dlib pipeline, API) and smoke_test.py
├── Dockerfile, requirements-deploy.txt, render.yaml   # Deployment (Docker, Render)
├── .github/workflows/ci.yml     # CI: pytest, then build the image and run the smoke test against MongoDB
├── requirements.txt             # Local development
└── README.md
```

## How blink detection works

1. **Capture.** `web/liveness-client.js` grabs a 640-pixel-wide frame about 12 times a second into a queue, and
   uploads the queue in batches with one request in flight at a time. A slow server or network never lowers the
   sampling rate; frames just travel in bigger batches.
2. **Find the face once per batch.** HOG face detection is the slow step (about 90 ms per frame on a laptop and
   several times that on a free cloud instance), so it runs on a half-size copy of the first frame of each batch.
   The face box is reused for the following frames and detected again only if the face moves.
3. **Measure the eyes on every frame.** dlib's 68-point landmark model (about 1 ms) gives six points per eye, and
   EAR = (sum of the two lid-to-lid distances) / (2 × corner-to-corner distance). dlib rounds landmarks to whole
   pixels, and an open eye is only 4-6 pixels tall at webcam resolution, so the face crop is enlarged to about
   300 px before the landmark model runs (this lowered the frame-to-frame EAR noise by about a third).
4. **Personal threshold.** Instead of a fixed "EAR below 0.25 means closed" rule, the detector keeps the median
   of the last ~2 s of open-eye EAR values as that person's baseline. A blink is counted when EAR falls below 80%
   of the baseline, reaches below 72%, and is back above 88% within 0.8 s.

**Why the first version missed blinks.** It sent one frame per request and waited for the answer, so on the
free server it analysed about one frame per second, while a blink lasts 100-400 ms. And its fixed 0.25
threshold failed for faces whose open-eye EAR is lower: a smiling test photo measures 0.21 with the eyes open,
so the eyes always looked closed and a blink could never be counted.

**Measured** (synthetic blinks painted onto a real webcam photo, with head movement and sensor noise): no false
blinks in 50 s of open eyes; all two-frame blinks detected; a 12-frame batch is analysed in about 85 ms on a
laptop. In a browser test with a fake camera, the page counted each blink within 0.2 s and verified the person.

## Documentation

Full technical documentation (pipeline details, liveness design, data model, API, testing, limitations): [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Design notes

- **No ORM.** `app/models/*.py` are plain functions that build documents, which are inserted into MongoDB
  directly. `faceTemplate` is stored as a native array of 128 floats.
- **Indexes instead of foreign keys.** Unique indexes on `enrollmentId`, `verificationId` and `auditId`, plus
  lookup indexes on `personId`, give the uniqueness and lookup speed that SQL keys would otherwise provide.
- **Specific failure statuses.** Every failure mode maps to its own status value, so client applications can
  tell the user exactly what to fix (move closer, only one person in frame, blink, and so on).
- **Separate public API.** `/public/verify` has its own stable response contract, so the internal
  `/verifications` API can change without breaking integrations.
