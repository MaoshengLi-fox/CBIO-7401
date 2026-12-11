"""Per-dataset contract lock, readable by ``rxphys.contract.lock.verify_contract_lock``.

One file serves both sides: the evaluator verifies the artifacts it is given (inputs /
labels / split manifests / resolver / knowledge-base manifest) and the rxphys code hashes
against it; the ``build`` block records what the builder needs to reproduce the dataset
(source tables, builder code hashes including the alias table, configuration, overlay
resolver, protected-artifact fingerprint).
"""

from datetime import datetime, timezone

from .contract import CONTRACT_VERSION, PROFILE
from .util import file_sha256


def _entry(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def dataset_lock(out_root, *, rx, dataset_id, source_library, contract, build, splits, resolver_path, kb_dir):
    """Build the lock document for a published dataset directory (not yet written)."""
    from rxphys.contract.lock import CONTRACT_LOCK_SCHEMA, code_contract_hashes

    artifacts = {}
    for split in splits:
        artifacts[f"inputs_{split}"] = _entry(out_root / split / "input.jsonl")
        artifacts[f"labels_{split}"] = _entry(out_root / split / "private_labels.jsonl")
        artifacts[f"dataset_manifest_{split}"] = _entry(out_root / split / "manifest.json")
    artifacts["medication_resolver"] = _entry(resolver_path)
    artifacts["drug_knowledge_base_manifest"] = _entry(kb_dir / "manifest.json")
    return {
        "schema_version": CONTRACT_LOCK_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "dataset_id": dataset_id,
        "source_library": source_library,
        "profile": PROFILE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_after_utc": None,
        "policy": ("any change to a bound artifact or code hash requires a new dataset id "
                   "and rerunning every experiment on it"),
        "code": code_contract_hashes(),
        "artifacts": artifacts,
        "parameters": {"event_scope": contract.get("event_scope"), "task_scope": contract.get("event_scope")},
        "notes": "JAB-CTF dataset lock (time origins); see the build block for build provenance",
        "contract": contract,
        "build": dict(build, repository_root=str(rx)),
    }


def relock(dataset_root, *, progress=print):
    """Rebind a published dataset to the current contract code hashes without rebuilding it.

    Rewrites ``code`` in ``contract_lock.json`` (everything else, including the build provenance, is kept) and the
    ``contract_lock_sha256`` that ``manifest.json`` and every ``<subset>/manifest.json`` bind.  For contract-code changes
    that leave every published record unchanged (moving constants between modules, docstrings); a change to a record
    requires a new build."""
    import json
    from pathlib import Path

    from rxphys.contract.lock import code_contract_hashes

    from .safety import WriteGuard
    root = Path(dataset_root).resolve(strict=True)
    guard = WriteGuard()
    lock_path = guard.check(root / "contract_lock.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    previous = lock.get("code")
    lock["code"] = code_contract_hashes()
    lock["contract_version"], lock["profile"] = CONTRACT_VERSION, PROFILE
    lock.setdefault("relocks", []).append({"at_utc": datetime.now(timezone.utc).isoformat(), "previous_code": previous})
    guard.replace_json(lock_path, lock)
    sha = file_sha256(lock_path)
    rebound = []
    for manifest_path in [root / "manifest.json", *sorted(root.glob("*/manifest.json"))]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "contract_lock_sha256" in manifest:
            manifest["contract_lock_sha256"] = sha
            guard.replace_json(manifest_path, manifest)
            rebound.append(str(manifest_path.relative_to(root)))
    progress(f"relocked {root.name}: {len(rebound)} manifests rebound")
    return {"dataset_root": str(root), "contract_lock_sha256": sha, "code": lock["code"], "rebound": rebound}


__all__ = ["dataset_lock", "relock"]
