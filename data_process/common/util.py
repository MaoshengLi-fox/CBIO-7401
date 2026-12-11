"""Small helpers shared by every library package (paths, hashing, number parsing)."""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # RxPhysEval repository root
CONFIGS_DIR = ROOT / "data_process" / "configs"


def rxphys_root(explicit=None):
    """The repository root; ``rxphys`` is importable from here."""
    root = Path(explicit).resolve() if explicit else ROOT
    if not (root / "rxphys" / "contract" / "jab.py").is_file():
        raise FileNotFoundError(f"rxphys package not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def stable_fraction(seed, key):
    return int(hashlib.sha256(f"{seed}\0{key}".encode()).hexdigest(), 16) / (1 << 256)


def number(value):
    text = ("" if value is None else str(value)).strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return None
    result = float(text)
    return result if math.isfinite(result) else None


def slug(text):
    value = re.sub(r"[^a-z0-9]+", "_", str(text).casefold()).strip("_")
    return value or "unnamed"


def fmt(value):
    """Compact numeric rendering for item strings (MIMIC style, no exponent)."""
    if value == int(value) and abs(value) < 1e9:
        return str(int(value))
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
