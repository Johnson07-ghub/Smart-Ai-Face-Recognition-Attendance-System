import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime


logger = logging.getLogger(__name__)
SYNC_INTERVAL_SECONDS = max(1, int(os.environ.get("ATTENDANCE_SYNC_INTERVAL", "15")))


def initialize_local_sync_schema(connection):
    columns = {
        column[1]
        for column in connection.execute("PRAGMA table_info(attendance)").fetchall()
    }
    if "sync_id" not in columns:
        connection.execute("ALTER TABLE attendance ADD COLUMN sync_id TEXT")
    if "synced_at" not in columns:
        connection.execute("ALTER TABLE attendance ADD COLUMN synced_at TEXT")

    pending_rows = connection.execute(
        "SELECT rowid FROM attendance WHERE sync_id IS NULL"
    ).fetchall()
    connection.executemany(
        "UPDATE attendance SET sync_id=? WHERE rowid=?",
        [(str(uuid.uuid4()), row[0]) for row in pending_rows],
    )


def sync_pending_attendance(database_path, postgres_dsn):
    with closing(sqlite3.connect(database_path, timeout=5)) as local_connection:
        rows = local_connection.execute("""
            SELECT rowid, sync_id, name, time, student_id, photo_path
            FROM attendance
            WHERE synced_at IS NULL
            ORDER BY rowid
            LIMIT 100
        """).fetchall()

    if not rows:
        return 0

    import psycopg

    with psycopg.connect(postgres_dsn) as central_connection:
        with central_connection.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS attendance_records (
                    record_id UUID PRIMARY KEY,
                    student_name TEXT NOT NULL,
                    attendance_time TIMESTAMP NOT NULL,
                    local_student_id BIGINT,
                    photo_path TEXT
                )
            """)
            for _, sync_id, name, recorded_at, student_id, photo_path in rows:
                cursor.execute("""
                    INSERT INTO attendance_records (
                        record_id,
                        student_name,
                        attendance_time,
                        local_student_id,
                        photo_path
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (record_id) DO NOTHING
                """, (
                    uuid.UUID(sync_id),
                    name,
                    datetime.fromisoformat(recorded_at),
                    student_id,
                    photo_path,
                ))

    synced_at = datetime.now().isoformat(timespec="seconds")
    with closing(sqlite3.connect(database_path, timeout=5)) as local_connection:
        with local_connection:
            local_connection.executemany(
                "UPDATE attendance SET synced_at=? WHERE sync_id=? AND synced_at IS NULL",
                [(synced_at, row[1]) for row in rows],
            )

    return len(rows)


def start_sync_worker(database_path):
    postgres_dsn = os.environ.get("POSTGRES_DSN")
    if not postgres_dsn:
        logger.info("PostgreSQL sync is disabled; set POSTGRES_DSN to enable it.")
        return

    def run():
        while True:
            try:
                synced_count = sync_pending_attendance(database_path, postgres_dsn)
                if synced_count:
                    logger.info("Synced %s attendance records to PostgreSQL.", synced_count)
            except Exception:
                logger.exception("Could not sync attendance records to PostgreSQL; will retry.")
            time.sleep(SYNC_INTERVAL_SECONDS)

    threading.Thread(
        target=run,
        name="attendance-postgres-sync",
        daemon=True,
    ).start()
