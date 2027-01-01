"""Minimal Alembic-compatible SQLAlchemy metadata entry point."""
from backend.app.database.session import Base
from backend.app.database import models  # noqa: F401

target_metadata = Base.metadata
