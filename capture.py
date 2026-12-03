"""
Autonomous IoT capture bridge and folder uploader for Wildlife Camera Trap.

1. Watches the `captures/` directory and automatically uploads any new image
   (.jpg, .jpeg, .png) to the backend `/api/upload` endpoint for ML classification.
2. Polls the backend `/api/status` endpoint for `webcam_pending` motion triggers
   (sent by an ESP8266 PIR node to `POST /motion`) and captures a webcam frame
   directly into `captures/`, which is then uploaded and classified autonomously.
3. Optionally exposes a local `/motion` HTTP listener (`--listen-port`) when
   uploading to a remote backend (such as PythonAnywhere).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import sys
import threading
import time
from typing import Any

import httpx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CAPTURES_DIR = os.getenv("CAPTURES_DIR", os.path.join(BASE_DIR, "captures"))
DEFAULT_SERVER_URL = os.getenv("WILDLIFE_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_POLL_INTERVAL = float(os.getenv("CAPTURE_POLL_INTERVAL", "0.25"))
DEFAULT_CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
DEFAULT_LISTEN_PORT = int(os.getenv("CAPTURE_LISTEN_PORT", "0"))

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MANIFEST_FILENAME = ".uploaded_manifest.json"


def load_manifest(manifest_path: str) -> dict[str, dict[str, Any]]:
    """Load the record of already-uploaded files from disk."""
    if not os.path.exists(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_manifest(manifest_path: str, manifest: dict[str, dict[str, Any]]) -> None:
    """Persist the upload manifest atomically."""
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    tmp_path = f"{manifest_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    os.replace(tmp_path, manifest_path)


def is_file_ready(file_path: str, settle_seconds: float = 0.15) -> bool:
    """Return True once the image file exists, is non-empty, and is no longer growing."""
    try:
        stat1 = os.stat(file_path)
        if stat1.st_size <= 0:
            return False
        if settle_seconds > 0:
            time.sleep(settle_seconds)
            stat2 = os.stat(file_path)
            if stat2.st_size != stat1.st_size or stat2.st_mtime_ns != stat1.st_mtime_ns:
                return False
        with open(file_path, "rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def upload_capture_file(
    file_path: str,
    server_url: str,
    client: httpx.Client,
) -> dict[str, Any] | None:
    """Upload one image file to `{server_url}/api/upload` and return the detection JSON."""
    filename = os.path.basename(file_path)
    content_type = mimetypes.guess_type(filename)[0] or "image/jpeg"
    url = f"{server_url.rstrip('/')}/api/upload"

    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
        if not image_bytes:
            return None

        response = client.post(
            url,
            files={"file": (filename, image_bytes, content_type)},
        )
    except httpx.RequestError as exc:
        print(f"[capture] Upload connection error for {filename}: {exc}", flush=True)
        return None
    except OSError as exc:
        print(f"[capture] Failed to read {filename}: {exc}", flush=True)
        return None

    if response.status_code >= 400:
        detail = response.text
        try:
            payload = response.json()
            if isinstance(payload, dict) and "detail" in payload:
                detail = str(payload["detail"])
        except ValueError:
            pass
        print(
            f"[capture] Server rejected {filename} (HTTP {response.status_code}): {detail}",
            flush=True,
        )
        # Do not retry permanent 4xx validation errors endlessly; caller can handle by status.
        if 400 <= response.status_code < 500:
            return {"_permanent_error": True, "status_code": response.status_code, "detail": detail}
        return None

    try:
        data = response.json()
    except ValueError:
        print(f"[capture] Invalid JSON response for {filename}", flush=True)
        return None

    conf_pct = float(data.get("confidence", 0.0)) * 100.0
    print(
        f"[capture] Uploaded & classified {filename} -> "
        f"{data.get('label')} ({conf_pct:.1f}%, {data.get('lighting_condition')})",
        flush=True,
    )
    return data


def process_captures_once(
    captures_dir: str,
    server_url: str,
    manifest_path: str,
    client: httpx.Client,
    settle_seconds: float = 0.15,
) -> int:
    """Scan `captures_dir` once, upload any un-uploaded images, and return upload count."""
    os.makedirs(captures_dir, exist_ok=True)
    manifest = load_manifest(manifest_path)
    uploaded_count = 0

    try:
        entries = sorted(os.listdir(captures_dir))
    except OSError:
        return 0

    for name in entries:
        if name.startswith(".") or name.endswith((".tmp", ".part")):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue

        file_path = os.path.join(captures_dir, name)
        if not os.path.isfile(file_path):
            continue

        try:
            stat = os.stat(file_path)
        except OSError:
            continue

        recorded = manifest.get(name)
        if (
            recorded
            and recorded.get("size") == stat.st_size
            and recorded.get("mtime_ns") == stat.st_mtime_ns
        ):
            continue

        if not is_file_ready(file_path, settle_seconds=settle_seconds):
            continue

        result = upload_capture_file(file_path, server_url, client)
        if result is None:
            continue

        manifest[name] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "detection_id": result.get("id"),
            "label": result.get("label"),
            "error": result.get("detail") if result.get("_permanent_error") else None,
        }
        save_manifest(manifest_path, manifest)
        if not result.get("_permanent_error"):
            uploaded_count += 1

    return uploaded_count


class WebcamCapturer:
    """Thread-safe wrapper around OpenCV VideoCapture for local motion-triggered snapshots."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._cam = None
        self._cv2 = None
        self._init_camera()

    def _init_camera(self) -> None:
        try:
            import cv2
        except ImportError:
            print(
                "[capture] opencv-python not installed; running in captures/ folder-watch mode only.",
                flush=True,
            )
            return

        self._cv2 = cv2
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cam = cv2.VideoCapture(self.camera_index, backend)
        if not cam.isOpened():
            cam.release()
            print(
                f"[capture] Webcam index {self.camera_index} not found; "
                "running in captures/ folder-watch mode only.",
                flush=True,
            )
            return

        time.sleep(0.5)
        self._cam = cam
        print(f"[capture] Webcam {self.camera_index} ready for ESP8266 motion triggers.", flush=True)

    @property
    def available(self) -> bool:
        return self._cam is not None and self._cv2 is not None

    def capture_to_dir(self, captures_dir: str) -> str | None:
        """Capture a fresh frame from the webcam and save it atomically into `captures_dir`."""
        if not self.available:
            return None

        os.makedirs(captures_dir, exist_ok=True)
        with self._lock:
            for _ in range(5):
                self._cam.read()
            ok, frame = self._cam.read()

        if not ok or frame is None:
            print("[capture] Webcam frame capture failed.", flush=True)
            return None

        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
        final_path = os.path.join(captures_dir, filename)
        tmp_path = os.path.join(captures_dir, f".{filename}.tmp")

        ok_encode, buf = self._cv2.imencode(".jpg", frame)
        if not ok_encode:
            print("[capture] Failed to encode webcam frame as JPEG.", flush=True)
            return None

        with open(tmp_path, "wb") as f:
            f.write(buf.tobytes())
        os.replace(tmp_path, final_path)
        print(f"[capture] Saved webcam frame to {final_path}", flush=True)
        return final_path

    def close(self) -> None:
        with self._lock:
            if self._cam is not None:
                self._cam.release()
                self._cam = None


def _start_motion_listener(port: int, capturer: WebcamCapturer, captures_dir: str) -> ThreadingHTTPServer:
    """Start an optional HTTP `/motion` listener for standalone/remote-backend setups."""

    class MotionHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ("/motion", "/api/motion"):
                self.send_response(404)
                self.end_headers()
                return

            threading.Thread(
                target=capturer.capture_to_dir,
                args=(captures_dir,),
                daemon=True,
            ).start()
            body = b'{"capture": true, "status": "capturing"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), MotionHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[capture] Listening for direct ESP8266 POST /motion on http://0.0.0.0:{port}", flush=True)
    return server


def run_loop(
    captures_dir: str,
    server_url: str,
    poll_interval: float,
    camera_index: int,
    listen_port: int,
    no_camera: bool = False,
) -> None:
    """Run the autonomous folder-watcher and motion-capture loop until interrupted."""
    os.makedirs(captures_dir, exist_ok=True)
    manifest_path = os.path.join(captures_dir, MANIFEST_FILENAME)

    capturer = WebcamCapturer(camera_index) if not no_camera else None
    http_server = (
        _start_motion_listener(listen_port, capturer, captures_dir)
        if listen_port > 0 and capturer is not None
        else None
    )

    print(
        f"[capture] Watching {captures_dir} -> uploading autonomously to {server_url}/api/upload",
        flush=True,
    )

    last_handled_seq: int | None = None
    try:
        with httpx.Client(timeout=30.0) as client:
            while True:
                # 1. Check backend for ESP8266 /motion triggers if a webcam is available
                if capturer is not None and capturer.available:
                    try:
                        resp = client.get(f"{server_url}/api/status", timeout=3.0)
                        if resp.status_code == 200:
                            status = resp.json()
                            motion_seq = int(status.get("motion_seq", 0))
                            if status.get("webcam_pending") and motion_seq != last_handled_seq:
                                last_handled_seq = motion_seq
                                capturer.capture_to_dir(captures_dir)
                    except httpx.RequestError:
                        pass

                # 2. Upload any new image present in captures/
                process_captures_once(captures_dir, server_url, manifest_path, client)
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\n[capture] Stopping capture bridge.", flush=True)
    finally:
        if http_server is not None:
            http_server.shutdown()
            http_server.server_close()
        if capturer is not None:
            capturer.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Wildlife Camera Trap Capture & Upload Bridge")
    parser.add_argument("--captures-dir", default=DEFAULT_CAPTURES_DIR, help="Directory to watch for captures")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL, help="Backend base URL")
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL, help="Polling interval in seconds")
    parser.add_argument("--camera-index", type=int, default=DEFAULT_CAMERA_INDEX, help="OpenCV webcam index")
    parser.add_argument(
        "--listen-port",
        type=int,
        default=DEFAULT_LISTEN_PORT,
        help="Optional local HTTP port to accept POST /motion directly (useful with remote backends)",
    )
    parser.add_argument("--no-camera", action="store_true", help="Disable webcam and only watch captures/")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    run_loop(
        captures_dir=os.path.abspath(args.captures_dir),
        server_url=args.server_url.rstrip("/"),
        poll_interval=args.poll_interval,
        camera_index=args.camera_index,
        listen_port=args.listen_port,
        no_camera=args.no_camera,
    )
