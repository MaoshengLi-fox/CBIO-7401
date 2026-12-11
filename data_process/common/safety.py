"""Write confinement for multi-center builds inside the RxPhysEval repository.

Outputs may only land under data/ (new dataset roots and data/pipeline work
dirs). The frozen MIMIC JAB, configs (including the frozen drug knowledge base), the
raw source directories and the code tree are never written.
"""

import os
from pathlib import Path

from .util import ROOT, content_hash, file_sha256, json_text

PROTECTED = ("data/jab", "configs", "data_process", "rxphys", "docs", "tests")   # configs/ includes the frozen drug KB


def is_within(path, parent):
    return path == parent or parent in path.parents


class WriteGuard:
    def __init__(self, source_roots=()):
        self.allowed = (ROOT / "data").resolve()
        self.forbidden = tuple((ROOT / p).resolve() for p in PROTECTED) + tuple(Path(p).resolve() for p in source_roots)

    def check(self, path):
        p = Path(path).expanduser().absolute()
        resolved = p.resolve()
        if resolved == self.allowed or not is_within(resolved, self.allowed):
            raise ValueError(f"Outputs must be below {self.allowed}: {p}")
        if any(is_within(resolved, x) or is_within(x, resolved) for x in self.forbidden):
            raise ValueError(f"Protected path: {p}")
        for part in (p, *p.parents):
            if part.is_symlink():
                raise ValueError(f"Symlink output is not allowed: {p}")
            if part == self.allowed:
                break
        return p

    def mkdir_new(self, path):
        p = self.check(path)
        if p.exists():
            raise FileExistsError(f"Output already exists; use a new run directory: {p}")
        p.mkdir(mode=0o700, parents=True, exist_ok=False)
        return p

    def open_new(self, path):
        p = self.check(path)
        if not p.parent.is_dir():
            raise ValueError(f"Create the guarded parent first: {p.parent}")
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        return os.fdopen(fd, "w", encoding="utf-8", newline="\n")

    def write_json(self, path, value):
        with self.open_new(path) as f:
            f.write(json_text(value) + "\n")

    def replace_json(self, path, value):
        """Atomically replace an existing guarded JSON file (``relock`` only; published records are never rewritten)."""
        p = self.check(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        tmp = self.check(p.with_name(p.name + ".tmp"))
        if tmp.exists():
            raise FileExistsError(tmp)
        with self.open_new(tmp) as f:
            f.write(json_text(value) + "\n")
        os.replace(tmp, p)


IGNORED_FILES = {".DS_Store", "Thumbs.db"}


def protected_fingerprint(rxphys=None, full_hash=False):
    """Fingerprint of the frozen MIMIC JAB and configs (which hold the frozen drug knowledge base)."""
    root = Path(rxphys) if rxphys else ROOT
    entries = []
    for rel in ("data/jab", "configs"):   # configs/drugkb/knowledge_base is the frozen drug KB
        base = root / rel
        paths = sorted(base.rglob("*")) if base.is_dir() else [base]
        for p in paths:
            if p.name in IGNORED_FILES:
                continue  # Finder metadata is not a frozen artifact
            if not p.exists():
                entries.append({"path": str(p), "missing": True})
            elif p.is_file():
                s = p.stat()
                row = {"path": str(p), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}
                if full_hash:
                    row["sha256"] = file_sha256(p)
                entries.append(row)
    return {"mode": "sha256" if full_hash else "metadata", "files": len(entries), "digest": content_hash(entries)}


def check_disjoint(*paths):
    resolved = [Path(x).resolve() for x in paths]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1:]:
            if is_within(a, b) or is_within(b, a):
                raise ValueError(f"Paths must be disjoint: {a} / {b}")
