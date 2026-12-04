"""
MongoDB connection setup using PyMongo (synchronous driver).
Replaces the old SQLAlchemy engine/session for this project.
"""
from pymongo import MongoClient
from pymongo.database import Database

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "face_service"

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
