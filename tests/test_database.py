import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.db import create_database_engine, initialize_database
from database.models import (
    ApplicationLog,
    DetectionHistory,
    ModelMetrics,
)
from database.schemas import DetectionHistoryCreate, ModelMetricsCreate


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "test.sqlite"
        database_url = f"sqlite:///{database_path.as_posix()}"
        self.engine = create_database_engine(database_url)
        initialize_database(self.engine)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
        )

    def tearDown(self):
        self.engine.dispose()
        self.temporary_directory.cleanup()

    def test_initialization_creates_all_required_tables(self):
        table_names = set(inspect(self.engine).get_table_names())
        self.assertEqual(
            table_names,
            {
                "detection_history",
                "model_metrics",
                "application_logs",
                "users",
                "user_sessions",
                "auth_login_attempts",
            },
        )
        self.assertIn(
            "user_id",
            {column["name"] for column in inspect(self.engine).get_columns("detection_history")},
        )
        self.assertEqual(
            len(inspect(self.engine).get_foreign_keys("user_sessions")),
            1,
        )

    def test_initialization_adds_owner_column_without_losing_existing_history(self):
        legacy_path = Path(self.temporary_directory.name) / "legacy.sqlite"
        legacy_engine = create_database_engine(
            f"sqlite:///{legacy_path.as_posix()}"
        )
        try:
            with legacy_engine.begin() as connection:
                connection.exec_driver_sql(
                    """
                    CREATE TABLE detection_history (
                        id INTEGER PRIMARY KEY,
                        filename VARCHAR(255) NOT NULL,
                        detection_type VARCHAR(10) NOT NULL,
                        predicted_class VARCHAR(4),
                        prediction_score FLOAT,
                        model_name VARCHAR(128) NOT NULL,
                        processing_time FLOAT NOT NULL,
                        created_at DATETIME NOT NULL,
                        status VARCHAR(10) NOT NULL,
                        request_id VARCHAR(36)
                    )
                    """
                )
                connection.execute(
                    text(
                        """
                        INSERT INTO detection_history (
                            filename, detection_type, predicted_class,
                            prediction_score, model_name, processing_time,
                            created_at, status, request_id
                        ) VALUES (
                            'legacy.jpg', 'IMAGE', 'REAL', 0.8, 'MobileNetV2',
                            0.25, '2026-12-01 00:00:00', 'SUCCESS', NULL
                        )
                        """
                    )
                )

            initialize_database(legacy_engine)

            with legacy_engine.connect() as connection:
                row = connection.execute(
                    text(
                        "SELECT filename, user_id FROM detection_history WHERE id = 1"
                    )
                ).one()
            self.assertEqual(row.filename, "legacy.jpg")
            self.assertIsNone(row.user_id)
        finally:
            legacy_engine.dispose()

    def test_records_can_be_inserted_retrieved_and_deleted(self):
        with self.session_factory() as session:
            detection = DetectionHistory(
                filename="sample.jpg",
                detection_type="IMAGE",
                predicted_class="REAL",
                prediction_score=0.83,
                model_name="MobileNetV2",
                processing_time=0.42,
                status="SUCCESS",
                request_id="4ec6f06a-d959-4aa3-8de0-88c08b931590",
            )
            metrics = ModelMetrics(
                model_name="MobileNetV2",
                accuracy=0.8,
                precision=0.79,
                recall=0.81,
                f1_score=0.8,
                roc_auc=None,
                evaluation_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
                evaluation_source="verified test fixture",
            )
            log = ApplicationLog(
                event_type="DATABASE_TEST",
                message="Temporary database CRUD check.",
            )
            session.add_all([detection, metrics, log])
            session.commit()

            detection_id = detection.id
            metrics_id = metrics.id
            log_id = log.id

            retrieved_detection = session.get(DetectionHistory, detection_id)
            retrieved_metrics = session.get(ModelMetrics, metrics_id)
            retrieved_log = session.get(ApplicationLog, log_id)
            self.assertEqual(retrieved_detection.filename, "sample.jpg")
            self.assertEqual(retrieved_detection.prediction_score, 0.83)
            self.assertEqual(retrieved_metrics.roc_auc, None)
            self.assertEqual(retrieved_log.event_type, "DATABASE_TEST")

            session.delete(retrieved_detection)
            session.commit()
            self.assertIsNone(session.get(DetectionHistory, detection_id))

    def test_database_constraints_reject_invalid_detection_values(self):
        with self.session_factory() as session:
            session.add(
                DetectionHistory(
                    filename="invalid.jpg",
                    detection_type="IMAGE",
                    predicted_class="REAL",
                    prediction_score=1.2,
                    model_name="MobileNetV2",
                    processing_time=0.1,
                    status="SUCCESS",
                )
            )
            with self.assertRaises(IntegrityError):
                session.commit()
            session.rollback()

    def test_schemas_validate_scores_and_detection_status(self):
        with self.assertRaises(ValidationError):
            DetectionHistoryCreate(
                filename="invalid.jpg",
                detection_type="IMAGE",
                predicted_class="FAKE",
                prediction_score=1.1,
                model_name="MobileNetV2",
                processing_time=0.1,
                status="SUCCESS",
            )

        with self.assertRaises(ValidationError):
            DetectionHistoryCreate(
                filename="failed.jpg",
                detection_type="IMAGE",
                predicted_class="REAL",
                prediction_score=0.8,
                model_name="MobileNetV2",
                processing_time=0.1,
                status="FAILED",
            )

        valid_metrics = ModelMetricsCreate(
            model_name="MobileNetV2",
            accuracy=0.8,
            precision=0.79,
            recall=0.81,
            f1_score=0.8,
            roc_auc=None,
            evaluation_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        self.assertIsNone(valid_metrics.roc_auc)


if __name__ == "__main__":
    unittest.main()
