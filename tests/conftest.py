"""Shared pytest setup.

The API tests run the real FastAPI app against mongomock, an in-memory stand-in for MongoDB, so
the suite needs no database server. MongoClient is swapped before the app is imported.
"""
import os
import sys

import mongomock
import pymongo
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pymongo.MongoClient = mongomock.MongoClient


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)
