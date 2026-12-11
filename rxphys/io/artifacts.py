"""Artifact I/O, hashing, and deterministic output for JAB evaluation."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator


class ArtifactError(ValueError):
    """Raised when an authoritative JAB artifact violates its contract."""


@dataclass(frozen=True, slots=True)
class Issue:
    sample_id: str | None
    issue_type: str
    detail: str
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"Artifact not found: {artifact}")
    with artifact.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ArtifactError(
                    f"Invalid JSON at {artifact}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ArtifactError(f"Expected object at {artifact}:{line_number}")
            yield line_number, value


def load_json(path: str | Path) -> dict[str, Any]:
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"Artifact not found: {artifact}")
    value = json.loads(artifact.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ArtifactError(f"Expected JSON object: {artifact}")
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_failure_index(
    path: str | Path | None,
) -> tuple[dict[str, dict[str, Any]], list[Issue]]:
    if path is None:
        return {}, []
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"Failure artifact not found: {artifact}")

    index: dict[str, dict[str, Any]] = {}
    issues: list[Issue] = []
    for line_number, record in iter_jsonl(artifact):
        value = record.get("sample_id") or record.get("record_id") or record.get("case_id")
        if value is None:
            issues.append(
                Issue(None, "failure_without_id", f"line {line_number}", str(artifact))
            )
            continue
        sample_id = str(value)
        if sample_id in index:
            issues.append(
                Issue(
                    sample_id,
                    "duplicate_failure",
                    f"line {line_number}",
                    str(artifact),
                )
            )
            continue
        index[sample_id] = {
            "sample_id": sample_id,
            "error_type": record.get("error_type"),
            "error": record.get("error"),
            "attempts": record.get("attempts"),
        }
    return index, issues


def opaque_id(value: Any, *, namespace: str, salt: str) -> str:
    payload = f"{namespace}|{salt}|{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def finite_float(value: Any, field: str) -> float:
    if value is None or isinstance(value, bool):
        raise ArtifactError(f"{field} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"{field} must be numeric") from exc
    if not math.isfinite(result):
        raise ArtifactError(f"{field} must be finite")
    return result


def write_json(path: str | Path, value: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if value is None:
        return ""
    return value


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    fields: list[str] = []
    for row in materialized:
        for field in row:
            if field not in fields:
                fields.append(field)

    with destination.open("w", encoding="utf-8", newline="") as handle:
        if not fields:
            handle.write("")
            return destination
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in materialized:
            writer.writerow({field: _csv_cell(row.get(field)) for field in fields})
    return destination


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return destination


def write_table(path: str | Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    requested = Path(path)
    if requested.suffix != ".parquet":
        actual = write_csv(requested, rows)
        return {"path": str(actual), "format": "csv"}

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        fallback = requested.with_suffix(".jsonl")
        write_jsonl(fallback, rows)
        return {
            "path": str(fallback),
            "requested_path": str(requested),
            "format": "jsonl",
            "fallback_reason": "pyarrow_not_installed",
        }

    requested.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, requested)
    return {"path": str(requested), "format": "parquet"}


def artifact_metadata(path: str | Path) -> dict[str, Any]:
    artifact = Path(path)
    return {
        "path": str(artifact.resolve()),
        "bytes": artifact.stat().st_size,
        "sha256": sha256_file(artifact),
    }


def artifact_fingerprint(path: str | Path) -> dict[str, Any]:
    """Return location-independent provenance for a frozen derived artifact."""

    artifact = Path(path)
    return {
        "bytes": artifact.stat().st_size,
        "sha256": sha256_file(artifact),
    }


def assert_artifact_unchanged(
    name: str,
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    """Reject an artifact that changed while JAB evaluation was reading it."""

    changed = [
        field
        for field in ("path", "bytes", "sha256")
        if before.get(field) != after.get(field)
    ]
    if changed:
        details = ", ".join(
            f"{field}: {before.get(field)!r} -> {after.get(field)!r}"
            for field in changed
        )
        raise ArtifactError(
            f"Artifact changed during evaluation ({name}); rerun from an immutable "
            f"snapshot. {details}"
        )


# --- Drug Knowledge Base artifact helpers (byte-stable, atomic writes) ---

def stable_json(value: Any) -> str:
    """Return the canonical JSON representation used for semantic hashes."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def semantic_sha256(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_name_metadata(path: str | Path, *, records: int | None = None) -> dict[str, Any]:
    artifact = Path(path)
    result: dict[str, Any] = {
        "path": artifact.name,
        "bytes": artifact.stat().st_size,
        "sha256": file_sha256(artifact),
    }
    if records is not None:
        result["records"] = records
    return result


def write_json_atomic(path: str | Path, value: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> tuple[Path, int]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(stable_json(row))
            handle.write("\n")
            count += 1
    temporary.replace(destination)
    return destination, count
