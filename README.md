# Wildlife Camera Trap with Animal Recognition

An IoT web application and dashboard for receiving wildlife camera-trap images from an ESP32-CAM, classifying 15 animal species with a Keras 3 MobileNetV2 model, and inspecting detections in real time.

## Project Structure

- `ml_service/` — Dedicated FastAPI ML inference service (`POST /predict`, `GET /health`) loading `ml_service/models/animal_model.keras` and `ml_service/models/class_names.json`.
- `backend/` — Main FastAPI backend, SQLite3 (`detections.db`), `/uploads` static serving, PIR motion handshake (`/api/motion`, `/api/arm`, `/api/status`), and `ml_client.py` (supports `ML_MODE=http` locally and `ML_MODE=embedded` for single-worker WSGI hosts).
- `frontend/index.html` — Single-page dashboard with live 4-second polling, KPI summary, filterable gallery, zoomable Capture Inspector drawer, manual verification, Reset button, and ESP32-CAM Node Setup Guide.
- `wsgi.py` — WSGI entrypoint (`a2wsgi.ASGIMiddleware`) for PythonAnywhere deployment.
- `requirements-pythonanywhere.txt` — Lightweight dependencies (`ai-edge-litert` instead of full TensorFlow) tailored for PythonAnywhere Free Tier's 512 MB disk quota.
- `start_local.ps1` — PowerShell script to run both `ml_service` and `backend` locally.

## Run Locally

```powershell
.\start_local.ps1
```

Or run each service in its own terminal:
```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8001 --app-dir ml_service
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --app-dir backend
```
Then open `http://127.0.0.1:8000`.