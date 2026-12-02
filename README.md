# Wildlife Camera Trap with Animal Recognition

A 100% locally hosted IoT web application and dashboard for receiving wildlife camera-trap images from an ESP32-CAM over local Wi-Fi, classifying Indian forest wildlife species, and inspecting detections in real time.

## Project Structure

- `backend/main.py` — FastAPI server, SQLite3 (`detections.db`), `/uploads` static serving, and REST API endpoints (`POST /api/upload`, `GET /api/detections`, `PATCH /api/detections/{id}/review`).
- `backend/model_service.py` — Lighting condition detector (Daylight vs. Low-Light / Night IR), animal classifier with 70% confidence threshold, mock predictor for immediate testing, Keras `.h5`/`.keras` integration placeholder, and `ANIMAL_PROFILES` dictionary.
- `backend/requirements.txt` — Python dependencies.
- `frontend/index.html` — Single-page dashboard with live 4-second polling, KPI summary strip, filterable gallery, high-clarity image zoom inspector, species profile card, and manual review workflow.

## Setup & Run Locally

1. **Install Python dependencies:**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

2. **Start the FastAPI server on `0.0.0.0:8000`** (so the ESP32-CAM on the same local Wi-Fi network can reach your laptop):
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Open the Dashboard:**
   Visit [http://localhost:8000](http://localhost:8000) in your browser.
   Use **Simulate ESP32 Upload** in the top navigation bar to test image classification without hardware.

## Plugging in a Real Keras Model

1. Install TensorFlow: `pip install tensorflow`
2. Place your trained `.h5` or `.keras` model (e.g., MobileNetV2 trained on the 8 classes in `ANIMAL_CLASSES`) at `backend/models/wildlife_mobilenetv2.h5`.
3. Uncomment the TensorFlow loader block in `backend/model_service.py` and call `_predict_with_keras(image_path)` inside `predict_animal()`.
