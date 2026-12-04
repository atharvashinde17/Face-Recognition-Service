FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# dlib-bin is a prebuilt dlib (no 10-minute compile); face_recognition is installed without its
# dependency on the source-built "dlib" package.
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt \
 && pip install --no-deps face_recognition==1.3.0

COPY app ./app
COPY web ./web

EXPOSE 8000
# Render (and most hosts) pass the port in $PORT
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
