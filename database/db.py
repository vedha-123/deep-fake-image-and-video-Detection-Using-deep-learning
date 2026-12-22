import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base


DEFAULT_DATABASE_PATH = Path(
    os.environ.get(
        "DEEPFAKE_DATABASE_PATH",
        r"D:\Deepfake_Project\database\deepfake_detection.db",
    )
).expanduser()
DEFAULT_DATABASE_URL = (
    f"sqlite:///{DEFAULT_DATABASE_PATH.as_posix()}"
)
DATABASE_URL = os.environ.get("DEEPFAKE_DATABASE_URL", DEFAULT_DATABASE_URL)


def create_database_engine(database_url: str | URL = DATABASE_URL) -> Engine:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        raise ValueError("This application requires a SQLite database URL.")

    database_engine = create_engine(
        url,
        connect_args={"check_same_thread": False},
        pool_pre_ping=True,
    )
    if url.get_backend_name() == "sqlite":
        @event.listens_for(database_engine, "connect")
        def enable_foreign_keys(connection, _record) -> None:
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return database_engine


engine = create_database_engine()
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def initialize_database(bind: Engine = engine) -> None:
    database_path = bind.url.database
    if database_path and database_path != ":memory:":
        Path(database_path).expanduser().parent.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=bind)
    from database.migrations import migrate_existing_schema

    migrate_existing_schema(bind)


def get_db() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
