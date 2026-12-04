"""
App entrypoint. Run with:
    uvicorn app.main:app --reload
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.db.session import create_indexes
from app.api import enrollment, verification, audit, monitoring, liveness
from app.api import public

app = FastAPI(
    title="Face Recognition Service",
    description="Reusable Face Enrollment, Verification, Liveness, and Audit service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

create_indexes()

app.include_router(enrollment.router)
app.include_router(verification.router)
app.include_router(audit.router)
app.include_router(monitoring.router)
app.include_router(liveness.router)
app.include_router(public.router)


# Web pages (web/index.html at "/"). Mounted last so that every API route above takes precedence.
WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
