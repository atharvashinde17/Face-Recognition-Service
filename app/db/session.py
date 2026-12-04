"""
MongoDB connection setup using PyMongo (synchronous driver).
Replaces the old SQLAlchemy engine/session for this project.
"""
import os

from pymongo import MongoClient
from pymongo.database import Database

# Local MongoDB by default; in deployment MONGO_URI points to a MongoDB Atlas cluster.
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.environ.get("DB_NAME", "face_service")
# Public demo: when set, records are deleted automatically this many hours after they are created.
DATA_RETENTION_HOURS = float(os.environ.get("DATA_RETENTION_HOURS", "0"))

client = MongoClient(MONGO_URI)
db: Database = client[DB_NAME]

# Collections — equivalent to "tables" in the old SQL design.
enrollments_collection = db["enrollments"]
verifications_collection = db["verifications"]
audit_logs_collection = db["audit_logs"]


def get_db() -> Database:
    """
    FastAPI dependency — returns the database handle.
    Unlike SQLAlchemy's session, PyMongo's client/db objects are thread-safe
    and meant to be reused, so we just return the existing handle rather
    than opening/closing a new connection per request.
    """
    return db


def create_indexes():
    """
    Mongo has no foreign keys, so we create indexes manually to keep lookups
    fast and to enforce the kind of uniqueness SQL would give us via primary keys.
    Call this once at app startup.
    """
    enrollments_collection.create_index("enrollmentId", unique=True)
    enrollments_collection.create_index("personId")
    verifications_collection.create_index("verificationId", unique=True)
    verifications_collection.create_index("personId")
    verifications_collection.create_index("enrollmentId")
    audit_logs_collection.create_index("auditId", unique=True)
    audit_logs_collection.create_index("personId")

    if DATA_RETENTION_HOURS > 0:
        # TTL indexes: MongoDB deletes each document once its timestamp is older than the retention period.
        seconds = int(DATA_RETENTION_HOURS * 3600)
        for collection, field in ((enrollments_collection, "enrolledOn"),
                                  (verifications_collection, "verificationTimestamp"),
                                  (audit_logs_collection, "timestamp")):
            collection.create_index(field, expireAfterSeconds=seconds, name=f"{field}_ttl")
