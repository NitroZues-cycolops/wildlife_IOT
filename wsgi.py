"""
WSGI entrypoint for PythonAnywhere deployment.

Wraps the FastAPI ASGI app with a2wsgi.ASGIMiddleware and enables embedded
CPU-only ML inference so the entire app runs inside a single PythonAnywhere
WSGI worker without requiring a separate background ML server.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

os.environ.setdefault("ML_MODE", "embedded")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from a2wsgi import ASGIMiddleware
from main import app, init_db

init_db()
application = ASGIMiddleware(app)
