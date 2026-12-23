import argparse
import random
import time

from urllib3.exceptions import HTTPError
from pinecone import Pinecone
from backend.app.core.config import get_settings


SOURCE_INDEX = "mastermind-vectors"
TARGET_INDEX = "mastermind-cloud-vectors"
NAMESPACE = "shared-business-knowledge"

MODEL = "llama-text-embed-v2"
DIMENSION = 1024
BATCH_SIZE = 16

MAX_RETRIES = 8
REQUEST_TIMEOUT = 60
BATCH_DELAY = 1.0
TOTAL_RECORDS = 23108


def retry_request(operation, description):

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            return operation()

        except Exception as exc:

            status = getattr(exc, "status", None)
            error_text = str(exc).lower()

            # Stop on quota exhaustion instead of retrying endlessly.
            quota_error = any(
                phrase in error_text
                for phrase in (
                    "monthly limit",
                    "monthly quota",
                    "quota exceeded",
                    "insufficient quota",
                    "monthly usage limit",
                )
            )

            if quota_error:
                print(
                    "\nPinecone quota exhausted. "
                    "Existing progress is preserved.",
                    flush=True,
                )
                raise

            retryable = (
                status in (0, 408, 429, 500, 502, 503, 504)
                or isinstance(
                    exc,
                    (HTTPError, OSError, TimeoutError)
                )
                or any(
                    phrase in error_text
                    for phrase in (
                        "getaddrinfo",
                        "name resolution",
                        "failed to resolve",
                        "connection reset",
                        "connection refused",
                        "timed out",
                        "max retries exceeded",
                        "temporarily unavailable",
                    )
                )
            )

            if not retryable or attempt == MAX_RETRIES:
                print(
                    f"\n{description} failed. "
                    "Existing migration progress is preserved.",
                    flush=True,
                )
                raise

            delay = min(
                120,
                5 * (2 ** (attempt - 1))
            ) + random.uniform(0, 2)

            print(
                f"\n{description} encountered a temporary error "
                f"({type(exc).__name__}).",
                flush=True,
            )

            print(
                f"Retry {attempt}/{MAX_RETRIES} "
                f"in {delay:.1f} seconds...",
                flush=True,
            )

            time.sleep(delay)


def get_all_ids(index, description):

    print(f"Loading {description}...", flush=True)

    return retry_request(
        lambda: {
            record_id
            for page in index.list(
                namespace=NAMESPACE,
                _request_timeout=REQUEST_TIMEOUT,
            )
            for record_id in page
        },
        f"List {description}",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be greater than zero")

    settings = get_settings()

    if not settings.pinecone_api_key:
        raise RuntimeError("Pinecone API key is missing.")

    pc = Pinecone(api_key=settings.pinecone_api_key)

    source = retry_request(
        lambda: pc.Index(SOURCE_INDEX),
        "Connect to source index",
    )

    target = retry_request(
        lambda: pc.Index(TARGET_INDEX),
        "Connect to target index",
    )

    # Identify records already migrated.
    existing = get_all_ids(target, "existing cloud vectors")

    source_ids = get_all_ids(source, "source vectors")

    pending = sorted(source_ids - existing)

    previously_migrated = len(source_ids.intersection(existing))

    print("\n========== MIGRATION STATUS ==========")
    print(f"Source records: {len(source_ids)}")
    print(f"Previously migrated: {previously_migrated}")
    print(f"Remaining records: {len(pending)}")
    print(f"Current run limit: {args.limit}")
    print("======================================\n")

    migrated = 0
    skipped = 0

    total = len(source_ids) or TOTAL_RECORDS

    for start in range(0, len(pending), BATCH_SIZE):

        remaining = args.limit - migrated

        if remaining <= 0:
            break

        ids = pending[
            start:start + min(BATCH_SIZE, remaining)
        ]

        if not ids:
            continue

        print(
            f"Fetching {len(ids)} source records...",
            flush=True,
        )

        response = retry_request(
            lambda: source.fetch(
                ids=ids,
                namespace=NAMESPACE,
                _request_timeout=REQUEST_TIMEOUT,
            ),
            "Fetch source records",
        )

        records = []

        for record_id in ids:

            record = response.vectors.get(record_id)

            if record is None:
                skipped += 1
                continue

            metadata = dict(record.metadata or {})
            text = metadata.get("text", "")

            if not isinstance(text, str) or not text.strip():
                skipped += 1
                continue

            records.append({
                "id": record_id,
                "text": text,
                "metadata": metadata,
            })

        if not records:
            continue

        print(
            f"Generating {len(records)} embeddings...",
            flush=True,
        )

        embeddings = retry_request(
            lambda: pc.inference.embed(
                model=MODEL,
                inputs=[r["text"] for r in records],
                parameters={
                    "input_type": "passage",
                    "truncate": "END",
                    "dimension": DIMENSION,
                },
            ),
            "Generate embeddings",
        )

        vectors = list(embeddings)

        if len(vectors) != len(records):
            raise RuntimeError("Embedding count mismatch.")

        batch = []

        for record, embedding in zip(records, vectors):

            values = embedding["values"]

            if len(values) != DIMENSION:
                raise RuntimeError("Embedding dimension mismatch.")

            batch.append({
                "id": record["id"],
                "values": values,
                "metadata": record["metadata"],
            })

        print(
            f"Uploading {len(batch)} vectors...",
            flush=True,
        )

        # Retry only the upload if it fails.
        # Reuse the generated embeddings.
        result = retry_request(
            lambda: target.upsert(
                vectors=batch,
                namespace=NAMESPACE,
                _request_timeout=REQUEST_TIMEOUT,
            ),
            "Upload vectors",
        )

        if result.upserted_count != len(batch):
            raise RuntimeError("Unexpected upsert count.")

        existing.update(r["id"] for r in batch)

        migrated += len(batch)

        completed = previously_migrated + migrated

        percentage = (completed / total) * 100

        print(
            f"Current run: {migrated} | "
            f"Total: {completed}/{total} | "
            f"Progress: {percentage:.2f}% | "
            f"Skipped: {skipped}",
            flush=True,
        )

        print("-" * 60, flush=True)

        time.sleep(BATCH_DELAY)

    print("\n========== MIGRATION SUMMARY ==========")
    print(f"Previously migrated: {previously_migrated}")
    print(f"Newly migrated: {migrated}")
    print(f"Skipped records: {skipped}")
    print(f"Total migrated: {previously_migrated + migrated}")
    print("=======================================")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nMigration stopped by user. "
            "Successfully uploaded records are preserved."
        )
        raise SystemExit(130)