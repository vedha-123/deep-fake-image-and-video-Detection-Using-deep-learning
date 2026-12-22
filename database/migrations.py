from sqlalchemy import Engine, inspect


def migrate_existing_schema(bind: Engine) -> None:
    """Apply additive SQLite changes that create_all cannot apply to live tables."""
    inspector = inspect(bind)
    if "detection_history" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"] for column in inspector.get_columns("detection_history")
    }
    with bind.begin() as connection:
        if "user_id" not in existing_columns:
            connection.exec_driver_sql(
                "ALTER TABLE detection_history "
                "ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE SET NULL"
            )
        connection.exec_driver_sql(
            "CREATE INDEX IF NOT EXISTS ix_detection_history_user_created "
            "ON detection_history (user_id, created_at)"
        )
