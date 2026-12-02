"""
FastAPI Backend for Wildlife Camera Trap with Animal Recognition.

Runs 100% locally on port 8000, receives images from ESP32-CAM or browser uploads,
estimates lighting condition, runs animal classification, and stores results in SQLite.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import os
import sqlite3
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model_service import (
    ANIMAL_CLASSES,
    ANIMAL_PROFILES,
    detect_lighting_condition,
    get_profile,
    predict_animal,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(BASE_DIR, "detections.db")
FRONTEND_INDEX = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend", "index.html"))

os.makedirs(UPLOADS_DIR, exist_ok=True)


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_unknown BOOLEAN NOT NULL,
                lighting_condition TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                reviewed_label TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Wildlife Camera Trap API",
    description="Local IoT wildlife detection and species classification server.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


class ReviewRequest(BaseModel):
    reviewed_label: str


class ArmRequest(BaseModel):
    armed: bool


node_state = {
    "armed": True,
    "status_message": "Camera node standing by for PIR motion",
    "last_motion_at": None,
    "pending_capture": False,
}


def _row_to_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["is_unknown"] = bool(item["is_unknown"])
    effective_species = item["reviewed_label"] or item["predicted_class"]
    item["effective_species"] = effective_species
    item["image_url"] = f"/uploads/{item['image_filename']}"
    item["profile"] = get_profile(effective_species)
    return item


@app.get("/", include_in_schema=False)
async def serve_frontend():
    if os.path.exists(FRONTEND_INDEX):
        return FileResponse(FRONTEND_INDEX)
    return {"status": "ok", "message": "Wildlife Camera Trap API is running."}


@app.get("/api/health")
async def health_check():
    return {"status": "connected", "service": "Local FastAPI", "classes": ANIMAL_CLASSES}


@app.get("/api/status")
async def get_node_status():
    return {
        "armed": node_state["armed"],
        "status_message": node_state["status_message"],
        "last_motion_at": node_state["last_motion_at"],
        "pending_capture": node_state["pending_capture"],
    }


@app.post("/api/arm")
async def set_arm_state(payload: ArmRequest):
    node_state["armed"] = payload.armed
    if payload.armed:
        node_state["status_message"] = "Camera node standing by for PIR motion"
    else:
        node_state["pending_capture"] = False
        node_state["status_message"] = "System disarmed from web console"
    return {
        "armed": node_state["armed"],
        "status_message": node_state["status_message"],
        "last_motion_at": node_state["last_motion_at"],
        "pending_capture": node_state["pending_capture"],
    }


@app.post("/api/motion")
async def trigger_motion():
    if not node_state["armed"]:
        return {"capture": False, "reason": "System disarmed from web console"}

    node_state["last_motion_at"] = datetime.now(timezone.utc).isoformat()
    node_state["pending_capture"] = True
    node_state["status_message"] = "PIR motion detected. Prompting camera node to capture frame..."
    return {"capture": True, "resolution": "SVGA"}


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        # ESP32-CAM sometimes sends application/octet-stream; allow common image extensions too
        ext_check = os.path.splitext(file.filename or "")[1].lower()
        if ext_check not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    ext = os.path.splitext(file.filename or "capture.jpg")[1].lower() or ".jpg"
    safe_stem = "".join(
        c for c in os.path.splitext(file.filename or "capture")[0] if c.isalnum() or c in ("-", "_")
    )[:40] or "capture"
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{ts_slug}_{safe_stem}{ext}"
    file_path = os.path.join(UPLOADS_DIR, filename)

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    with open(file_path, "wb") as f:
        f.write(contents)

    try:
        lighting_condition = detect_lighting_condition(file_path)
        prediction = predict_animal(file_path)
    except Exception as exc:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"Failed to process image: {exc}") from exc

    iso_timestamp = datetime.now(timezone.utc).isoformat()

    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO detections (
                image_filename, predicted_class, confidence, is_unknown,
                lighting_condition, timestamp, reviewed_label
            ) VALUES (?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                filename,
                prediction["predicted_class"],
                prediction["confidence"],
                int(prediction["is_unknown"]),
                lighting_condition,
                iso_timestamp,
            ),
        )
        conn.commit()
        new_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (new_id,)).fetchone()
    finally:
        conn.close()

    node_state["pending_capture"] = False
    node_state["status_message"] = "Frame received and classified. Standing by for motion."

    return _row_to_dict(row)


@app.get("/api/detections")
async def list_detections(
    filter: str = Query("all", pattern="^(all|known|unknown)$"),
    search: Optional[str] = Query(None),
):
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM detections ORDER BY id DESC").fetchall()
    finally:
        conn.close()

    items = [_row_to_dict(r) for r in rows]

    if filter == "known":
        items = [i for i in items if not (i["is_unknown"] and not i["reviewed_label"])]
    elif filter == "unknown":
        items = [i for i in items if i["is_unknown"] and not i["reviewed_label"]]

    if search and search.strip():
        q = search.strip().lower()
        items = [
            i
            for i in items
            if q in i["effective_species"].lower()
            or q in i["predicted_class"].lower()
            or (i["profile"] and q in i["profile"]["scientific_name"].lower())
        ]

    return {
        "detections": items,
        "species_list": ANIMAL_CLASSES,
        "profiles": ANIMAL_PROFILES,
    }


@app.patch("/api/detections/{detection_id}/review")
async def review_detection(detection_id: int, payload: ReviewRequest):
    label = payload.reviewed_label.strip()
    if not label:
        raise HTTPException(status_code=400, detail="reviewed_label cannot be empty.")

    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Detection not found.")

        conn.execute(
            "UPDATE detections SET reviewed_label = ? WHERE id = ?",
            (label, detection_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()
    finally:
        conn.close()

    return _row_to_dict(updated)
