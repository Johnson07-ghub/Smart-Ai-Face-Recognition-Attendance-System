import sqlite3
import sys
import tempfile
import types
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from central_sync import initialize_local_sync_schema, sync_pending_attendance


class FakeCursor:
    def __init__(self, statements):
        self.statements = statements

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, parameters=None):
        self.statements.append((query, parameters))


class FakePostgresConnection:
    def __init__(self, statements):
        self.statements = statements

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def cursor(self):
        return FakeCursor(self.statements)


class CentralSyncTests(unittest.TestCase):
    def test_migration_queues_existing_attendance(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE attendance (name TEXT, time TEXT)")
        connection.execute(
            "INSERT INTO attendance (name, time) VALUES (?, ?)",
            ("Ada", "2026-01-02 09:30:00"),
        )

        initialize_local_sync_schema(connection)

        sync_id, synced_at = connection.execute(
            "SELECT sync_id, synced_at FROM attendance"
        ).fetchone()
        self.assertTrue(sync_id)
        self.assertIsNone(synced_at)
        connection.close()

    def test_upload_marks_local_record_synced_and_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = str(Path(temporary_directory) / "attendance.db")
            sync_id = "2f40d14f-1e3d-4c75-a534-7991df92592d"
            with closing(sqlite3.connect(database_path)) as connection:
                with connection:
                    connection.execute("""
                        CREATE TABLE attendance (
                            name TEXT,
                            time TEXT,
                            student_id INTEGER,
                            photo_path TEXT,
                            sync_id TEXT,
                            synced_at TEXT
                        )
                    """)
                    connection.execute("""
                        INSERT INTO attendance (
                            name, time, student_id, photo_path, sync_id
                        )
                        VALUES (?, ?, ?, ?, ?)
                    """, ("Ada", "2026-01-02 09:30:00", 7, None, sync_id))

            statements = []
            fake_psycopg = types.SimpleNamespace(
                connect=lambda dsn: FakePostgresConnection(statements)
            )
            unavailable_postgres = types.SimpleNamespace(
                connect=Mock(side_effect=ConnectionError("offline"))
            )
            with patch.dict(sys.modules, {"psycopg": unavailable_postgres}):
                with self.assertRaises(ConnectionError):
                    sync_pending_attendance(database_path, "postgresql://test")

            with closing(sqlite3.connect(database_path)) as connection:
                pending = connection.execute(
                    "SELECT synced_at FROM attendance WHERE sync_id=?",
                    (sync_id,),
                ).fetchone()[0]
            self.assertIsNone(pending)

            with patch.dict(sys.modules, {"psycopg": fake_psycopg}):
                self.assertEqual(
                    sync_pending_attendance(database_path, "postgresql://test"),
                    1,
                )
                self.assertEqual(
                    sync_pending_attendance(database_path, "postgresql://test"),
                    0,
                )

            insert = next(
                statement
                for statement in statements
                if "INSERT INTO attendance_records" in statement[0]
            )
            self.assertEqual(str(insert[1][0]), sync_id)
            with closing(sqlite3.connect(database_path)) as connection:
                synced_at = connection.execute(
                    "SELECT synced_at FROM attendance WHERE sync_id=?",
                    (sync_id,),
                ).fetchone()[0]
            self.assertTrue(synced_at)


if __name__ == "__main__":
    unittest.main()
