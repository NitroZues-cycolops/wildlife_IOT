import os
import time
from datetime import datetime
from threading import Lock

import cv2
import uvicorn
from fastapi import BackgroundTasks, FastAPI

SAVE_DIR = "captures"
os.makedirs(SAVE_DIR, exist_ok=True)

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # keep the webcam open all the time
if not cam.isOpened():
    raise SystemExit("Webcam not found")
time.sleep(1)                              # let exposure settle

cam_lock = Lock()
app = FastAPI()


def capture_image():
    with cam_lock:
        for _ in range(5):                 # throw away old buffered frames
            cam.read()
        ok, frame = cam.read()
    if not ok:
        print("Capture failed")
        return
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
    path = os.path.join(SAVE_DIR, name)
    cv2.imwrite(path, frame)
    print("Saved", path)
    # Phase 2 hook: identify_animal(path) -> describe(animal) -> dashboard


@app.post("/motion")
def motion(background_tasks: BackgroundTasks):
    background_tasks.add_task(capture_image)   # reply fast, capture after
    return {"status": "capturing"}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)   # 0.0.0.0 = reachable from the ESP8266