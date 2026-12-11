"""Dataset contract lock: the contract code hashes bound into every dataset and their verification.

The builder (``data_process.common.lock``) writes ``contract_lock.json`` next to every dataset with
``code_contract_hashes()`` inside; ``verify_contract_lock`` recomputes them, so a result can always be traced to the
contract it was produced with.  Only the contract itself is bound (the input / label definitions and the drug-class
lexicon); evaluators and models are versioned by their record schemas.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

CONTRACT_LOCK_SCHEMA = "rxphys_jab_contract_lock_1.0"
_HERE = Path(__file__).resolve().parent


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_contract_hashes() -> dict[str, str]:
    return {"contract_jab": _sha(_HERE / "jab.py"), "drug_classes": _sha(_HERE / "drug_classes.py")}


def verify_contract_lock(lock: dict[str, Any]) -> dict[str, Any]:
    """Compare the lock's code block with the running code → {matches, mismatches: {name: (locked, current)}, unbound}."""
    current = code_contract_hashes()
    locked = lock.get("code") or {}
    mismatches = {k: (locked[k], current[k]) for k in current if k in locked and locked[k] != current[k]}
    return {"matches": all(k in locked and locked[k] == current[k] for k in current), "mismatches": mismatches,
            "unbound": sorted(set(current) - set(locked)), "contract_version": lock.get("contract_version")}


__all__ = ["CONTRACT_LOCK_SCHEMA", "code_contract_hashes", "verify_contract_lock"]
