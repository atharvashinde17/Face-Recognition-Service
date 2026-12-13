"""API tests: liveness sessions, the liveness gate on verification, and session expiry."""
import uuid

from tests.helpers import blink_sequence, load_photo, to_b64


def start(client):
    r = client.post("/liveness/start")
    assert r.status_code == 200
    return r.json()["sessionId"]


def send(client, sid, frames, fps=12, start_ms=0.0):
    body = {"sessionId": sid, "images": [to_b64(f) for f in frames],
            "timestamps": [start_ms + i * 1000.0 / fps for i in range(len(frames))]}
    r = client.post("/liveness/frame", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def enroll(client):
    person = "test-" + uuid.uuid4().hex[:8]
    r = client.post("/enrollments", json={"personId": person, "personName": "Test Person",
                                          "image": to_b64(load_photo(640), quality=92)})
    assert r.status_code == 200 and r.json()["status"] == "ENROLLED", r.text
    return person


def test_batch_with_two_blinks_passes(client):
    sid = start(client)
    data = send(client, sid, blink_sequence("ooooocccoooooocccoo"))
    assert data["status"] == "PASSED"
    assert data["blinkCount"] == 2 and data["blinksRequired"] == 2
    assert data["framesProcessed"] > 0


def test_progress_is_reported_between_batches(client):
    sid = start(client)
    first = send(client, sid, blink_sequence("oooooocccooo", seed=1))
    assert first["status"] == "IN_PROGRESS" and first["blinkCount"] == 1
    assert first["eyeOpenness"] is not None and 0.8 < first["eyeOpenness"] < 1.3
    second = send(client, sid, blink_sequence("oocccoooo", seed=2), start_ms=2000)
    assert second["status"] == "PASSED"


def test_single_image_requests_still_work(client):
    sid = start(client)
    r = client.post("/liveness/frame", json={"sessionId": sid, "image": to_b64(load_photo())})
    assert r.status_code == 200 and r.json()["status"] in ("IN_PROGRESS", "FACE_NOT_FOUND")


def test_request_needs_an_image(client):
    sid = start(client)
    assert client.post("/liveness/frame", json={"sessionId": sid}).status_code == 422


def test_unknown_session_is_404(client):
    r = client.post("/liveness/frame", json={"sessionId": "nope", "image": to_b64(load_photo())})
    assert r.status_code == 404


def test_verification_requires_a_passed_session_and_uses_it_once(client):
    person = enroll(client)
    verify_image = to_b64(load_photo(640), quality=92)

    sid = start(client)
    send(client, sid, blink_sequence("oooooooo", seed=3))  # no blinks yet
    r = client.post("/verifications", json={"personId": person, "sessionId": sid, "image": verify_image})
    assert r.json()["status"] == "LIVENESS_FAILED"

    sid = start(client)
    assert send(client, sid, blink_sequence("ooooocccoooooocccoo", seed=4))["status"] == "PASSED"
    r = client.post("/verifications", json={"personId": person, "sessionId": sid, "image": verify_image})
    assert r.json()["status"] == "VERIFIED", r.json()

    # The same liveness session cannot be replayed for a second verification.
    r = client.post("/verifications", json={"personId": person, "sessionId": sid, "image": verify_image})
    assert r.json()["status"] == "LIVENESS_FAILED"


def test_public_punch_in_after_liveness(client):
    person = enroll(client)
    sid = start(client)
    assert send(client, sid, blink_sequence("ooooocccoooooocccoo", seed=6))["status"] == "PASSED"
    r = client.post("/public/verify", json={"personId": person, "sessionId": sid,
                                            "image": to_b64(load_photo(640), quality=92)})
    body = r.json()
    assert body["canPunchIn"] is True and body["verificationStatus"] == "VERIFIED", body


def test_passed_session_expires(client, monkeypatch):
    import app.api.liveness as api
    sid = start(client)
    assert send(client, sid, blink_sequence("ooooocccoooooocccoo", seed=7))["status"] == "PASSED"
    real_time = api.time.time
    monkeypatch.setattr(api.time, "time", lambda: real_time() + api.PASSED_TTL_SECONDS + 1)
    assert api.get_session_status(sid).value == "FAILED"
