"""
Monitoring endpoints — Section 16: Service Status, Service Availability.
"""
from fastapi import APIRouter

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])


@router.get("/status")
def service_status():
    return {"service": "Face Recognition Service", "status": "UP"}


@router.get("/availability")
def service_availability():
    # Extend this later with real checks (DB ping, disk space, etc.)
    return {"available": True}
