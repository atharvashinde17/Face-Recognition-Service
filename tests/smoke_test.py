"""End-to-end smoke test against a running service (standard library only).

    python tests/smoke_test.py http://localhost:8000 test_photo_3.jpeg

Enrolls the photo as a new person, verifies the same person with the same photo (expects VERIFIED),
checks that an unknown person gets NOT_ENROLLED, and deletes the test enrollment again.
"""
import base64
import json
import sys
import urllib.request
import uuid


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def main(base, photo):
    image = base64.b64encode(open(photo, "rb").read()).decode()
    person = "smoke-" + uuid.uuid4().hex[:8]

    enrolled = call(base, "POST", "/enrollments", {"personId": person, "personName": "Smoke Test", "image": image})
    print("enroll:", enrolled)
    assert enrolled["success"] and enrolled["status"] == "ENROLLED", enrolled

    verified = call(base, "POST", "/verifications", {"personId": person, "image": image})
    print("verify same person:", verified)
    assert verified["status"] == "VERIFIED", verified

    unknown = call(base, "POST", "/verifications", {"personId": "unknown-" + person, "image": image})
    print("verify unknown person:", unknown)
    assert unknown["status"] == "NOT_ENROLLED", unknown

    call(base, "DELETE", "/enrollments/" + enrolled["enrollmentId"])
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), sys.argv[2])
