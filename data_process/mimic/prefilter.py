"""Slice the large MIMIC-IV tables down to the selected stays before parsing them in Python.

``chartevents`` (3.3 GB gz) and ``labevents`` (2.5 GB gz) cannot be parsed row by row in
Python at acceptable speed; a ``gzip -dc | awk`` pass keyed on ``stay_id`` / ``hadm_id``
(and on the item ids the builder needs) takes ~2 minutes per table and writes a small
CSV into the build's work directory.  The slices are inputs to the adapter only; the
lock records the *source* table hashes.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from ..common.adapter_base import header_of
from ..common.util import file_sha256


def prefilter(source, target, *, key_column, keys, item_column=None, items=None, tolerate_truncated=False):
    """Write rows of ``source`` (csv.gz) whose ``key_column`` ∈ keys (and ``item_column`` ∈ items) to ``target`` (csv)."""
    source, target = Path(source), Path(target)
    header = header_of(source)
    k = header.index(key_column) + 1
    program = f'BEGIN{{FS=","}} NR==FNR{{s[$1]=1;next}} FNR==1{{print;next}} ($({k}) in s)'
    if item_column is not None:
        i = header.index(item_column) + 1
        items_text = ",".join(str(x) for x in sorted(set(items)))
        program = (f'BEGIN{{FS=","; split("{items_text}",a,","); for(j in a) it[a[j]]=1}} '
                   f'NR==FNR{{s[$1]=1;next}} FNR==1{{print;next}} (($({k}) in s) && ($({i}) in it))')
    import tempfile
    keys_file = Path(tempfile.mkstemp(suffix=".keys")[1])   # system tmp: connected folders may forbid deletion
    keys_file.write_text("\n".join(str(x) for x in sorted(set(keys))) + "\n", encoding="utf-8")
    gzip_bin = shutil.which("pigz") or shutil.which("gzip")
    if gzip_bin is None:
        raise RuntimeError("gzip is required for the MIMIC prefilter")
    with target.open("w", encoding="utf-8") as out:
        dc = subprocess.Popen([gzip_bin, "-dc", str(source)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        awk = subprocess.Popen(["awk", program, str(keys_file), "-"], stdin=dc.stdout, stdout=out, stderr=subprocess.PIPE, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin:/usr/local/bin"})
        dc.stdout.close()
        awk_err = awk.communicate()[1]
        dc_err = dc.communicate()[1]
    if awk.returncode != 0:
        raise RuntimeError(f"awk prefilter failed on {source.name}: {awk_err.decode(errors='replace')[:400]}")
    truncated = dc.returncode != 0
    if truncated and not tolerate_truncated:
        raise RuntimeError(f"{source.name} is not a complete gzip stream ({dc_err.decode(errors='replace')[:200]}); "
                           "re-download it or set mimic_prefilter tolerance explicitly")
    try:
        keys_file.unlink()
    except OSError:
        pass
    with target.open("r", encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1
    return {"source": str(source), "source_sha256": file_sha256(source), "slice": str(target), "rows": rows,
            "source_truncated": truncated, "key_column": key_column, "item_column": item_column}


__all__ = ["prefilter"]
