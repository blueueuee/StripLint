"""FastAPI transport layer exposing StripLint's deterministic engine and vision pipeline."""

from backend.api.main import app, create_app

__all__ = ["app", "create_app"]
