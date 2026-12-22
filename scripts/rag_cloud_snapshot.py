import argparse
import base64
import gzip
import hashlib
import os
import sqlite3
import tempfile
from pathlib import Path

from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.database.session import get_engine


CHUNK_SIZE = 256 * 1024
TABLE = "rag_index_snapshot"


def verify_database(path):
    connection = sqlite3.connect(str(path))

    try:
        result = connection.execute(
            "PRAGMA quick_check"
        ).fetchone()

        if result[0] != "ok":
            raise RuntimeError("SQLite integrity check failed.")

        required_tables = {
            "index_manifest",
            "chunks",
            "kg_entities",
            "kg_relations",
        }

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

        if not required_tables.issubset(tables):
            raise RuntimeError("Required RAG tables are missing.")

    finally:
        connection.close()


def upload_snapshot():

    settings = get_settings()
    source = Path(settings.rag_local_index_path).resolve()

    if not settings.mysql_host.lower().endswith(".tidbcloud.com"):
        raise RuntimeError("Expected a TiDB Cloud connection.")

    if not settings.mysql_ssl:
        raise RuntimeError("Enable MySQL SSL before uploading.")

    if not source.is_file():
        raise FileNotFoundError(source)

    verify_database(source)

    # Create a consistent SQLite backup, including committed WAL data.
    with tempfile.TemporaryDirectory() as temp_dir:

        backup = Path(temp_dir) / "rag_backup.sqlite"

        source_db = sqlite3.connect(
            source.as_uri() + "?mode=ro",
            uri=True,
        )

        backup_db = sqlite3.connect(str(backup))

        try:
            source_db.backup(backup_db)
        finally:
            backup_db.close()
            source_db.close()

        verify_database(backup)

        compressed = gzip.compress(
            backup.read_bytes(),
            compresslevel=6,
        )

    checksum = hashlib.sha256(compressed).hexdigest()

    parts = [
        compressed[i:i + CHUNK_SIZE]
        for i in range(0, len(compressed), CHUNK_SIZE)
    ]

    engine = get_engine()

    with engine.begin() as connection:

        connection.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                part_no INT PRIMARY KEY,
                total_parts INT NOT NULL,
                checksum CHAR(64) NOT NULL,
                payload MEDIUMTEXT NOT NULL
            )
        """))

    # Replace the old snapshot in one transaction.
    with engine.begin() as connection:

        connection.execute(text(f"DELETE FROM {TABLE}"))

        for number, part in enumerate(parts):

            connection.execute(
                text(f"""
                    INSERT INTO {TABLE}
                    (part_no, total_parts, checksum, payload)
                    VALUES
                    (:part_no, :total_parts, :checksum, :payload)
                """),
                {
                    "part_no": number,
                    "total_parts": len(parts),
                    "checksum": checksum,
                    "payload": base64.b64encode(part).decode("ascii"),
                },
            )

            print(
                f"Uploaded chunk {number + 1}/{len(parts)}",
                flush=True,
            )

    print("\nSnapshot uploaded successfully.")
    print(f"Original size: {source.stat().st_size / 1048576:.2f} MB")
    print(f"Compressed size: {len(compressed) / 1048576:.2f} MB")
    print(f"Stored chunks: {len(parts)}")


def restore_snapshot():

    settings = get_settings()
    destination = Path(settings.rag_local_index_path).resolve()

    if not settings.mysql_host.lower().endswith(".tidbcloud.com"):
        raise RuntimeError("Expected a TiDB Cloud connection.")

    if not settings.mysql_ssl:
        raise RuntimeError("Enable MySQL SSL before restoring.")

    engine = get_engine()

    with engine.connect() as connection:

        rows = connection.execute(text(f"""
            SELECT part_no, total_parts, checksum, payload
            FROM {TABLE}
            ORDER BY part_no
        """)).mappings().all()

    if not rows:
        raise RuntimeError("No RAG snapshot found in TiDB.")

    expected_parts = rows[0]["total_parts"]
    expected_checksum = rows[0]["checksum"]

    if len(rows) != expected_parts:
        raise RuntimeError("Snapshot is incomplete.")

    for number, row in enumerate(rows):

        if (
            row["part_no"] != number
            or row["total_parts"] != expected_parts
            or row["checksum"] != expected_checksum
        ):
            raise RuntimeError("Snapshot metadata mismatch.")

    compressed = b"".join(
        base64.b64decode(row["payload"], validate=True)
        for row in rows
    )

    actual_checksum = hashlib.sha256(compressed).hexdigest()

    if actual_checksum != expected_checksum:
        raise RuntimeError("Snapshot checksum verification failed.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Restore only before the application starts.
    if any(
        Path(str(destination) + suffix).exists()
        for suffix in ("-wal", "-shm")
    ):
        raise RuntimeError(
            "SQLite sidecar files exist. Stop the application first."
        )

    with tempfile.TemporaryDirectory(
        dir=destination.parent
    ) as temp_dir:

        temporary = Path(temp_dir) / "rag_restored.sqlite"

        temporary.write_bytes(gzip.decompress(compressed))

        verify_database(temporary)

        os.replace(temporary, destination)

    print("RAG snapshot restored successfully.")
    print(f"Database path: {destination}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["upload", "restore"],
    )

    args = parser.parse_args()

    if args.action == "upload":
        upload_snapshot()
    else:
        restore_snapshot()


if __name__ == "__main__":
    main()