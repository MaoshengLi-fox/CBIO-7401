"""Evaluation subsets of a published dataset (``docs/TASK_DEFINITION.md`` §5).

    <dataset>/test_time_natural_<N>/   N time origins, one per stay (natural distribution over moments of the stay);
                                       eICU ≤ hospital_share_cap per hospital — the main table of T1 / T2 / T3
    <dataset>/test_time_stratified/    time origins, ≥ per_cell per (activity_bin × running_group) cell — the local ICU state
                                       at the origin, computed from the history only
    <dataset>/test_decision_<M>/       M post-decision origins (≤ decision_per_stay per stay);
                                       the T2 action-substitution tests are built on this subset
    <dataset>/test_time_allstays/      one time origin for every test stay (no hospital cap) — where the trainable models'
                                       T1 content read-outs are scored (the 1000-origin subset has too few decisions);
                                       LLMs stay on test_time_natural_<N>

Each subset carries ``input.jsonl``, ``private_labels.jsonl`` and, when the split has it, ``input.available_time.jsonl``
(charting-time visibility, same sample ids).  Selection reads the labels and provenance only; inputs are streamed.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from .contract import PROFILE
from .safety import WriteGuard
from .util import file_sha256, json_text

SUBSET_SCHEMA = "jab_v7_subset_1.0"
AVAILABLE_VARIANT = "input.available_time.jsonl"
NATURAL_SEED, STRATIFIED_SEED, DECISION_SEED, ALLSTAYS_SEED = 20260930, 20260931, 20260932, 20260933


def _dataset_manifest(dataset_root):
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    lock_path = dataset_root / "contract_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"dataset has no contract_lock.json: {dataset_root}")
    if manifest.get("contract_lock_sha256") != file_sha256(lock_path):
        raise ValueError("dataset manifest does not bind the contract lock; refusing to derive subsets")
    return manifest


def _capped_sample(candidates, n, *, per_stay, stays, seed, cluster_of=None, cluster_cap=None):
    rng = random.Random(seed)
    order = sorted(candidates, key=lambda s: hashlib.sha256(f"{seed}\0{s}".encode()).hexdigest())
    rng.shuffle(order)
    picked, per, per_cluster = [], Counter(), Counter()
    for sid in order:
        if len(picked) >= n:
            break
        stay = stays[sid]
        if per[stay] >= per_stay:
            continue
        if cluster_of is not None and cluster_cap is not None:
            c = cluster_of.get(sid)
            if c is not None and per_cluster[c] + 1 > max(1, int(cluster_cap * n)):
                continue
            per_cluster[c] += 1
        per[stay] += 1
        picked.append(sid)
    return picked


def _read(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _stream_select(source, target, ids, guard):
    """Copy the records of ``ids`` from ``source`` to ``target`` in ``ids`` order (two passes: offsets, then copy)."""
    wanted, offsets = set(ids), {}
    with Path(source).open("rb") as f:
        pos = 0
        for line in f:
            if line.strip():
                i = line.find(b'"sample_id"')
                q = line.find(b'"', line.find(b":", i) + 1)
                sid = line[q + 1:line.find(b'"', q + 1)].decode()
                if sid in wanted:
                    offsets[sid] = pos
            pos += len(line)
    missing = wanted - set(offsets)
    if missing:
        raise ValueError(f"{len(missing)} selected ids missing from {source}")
    with Path(source).open("rb") as f, guard.open_new(target) as out:
        for sid in ids:
            f.seek(offsets[sid])
            out.write(f.readline().decode("utf-8").rstrip("\n") + "\n")


def _write_subset(guard, dataset_root, split, name, ids, labels, manifest, selection):
    out_dir = dataset_root / name
    guard.mkdir_new(out_dir)
    source = dataset_root / split
    _stream_select(source / "input.jsonl", out_dir / "input.jsonl", ids, guard)
    with guard.open_new(out_dir / "private_labels.jsonl") as f:
        for sid in ids:
            f.write(json_text(labels[sid]) + "\n")
    extra = {}
    if (source / AVAILABLE_VARIANT).is_file():
        _stream_select(source / AVAILABLE_VARIANT, out_dir / AVAILABLE_VARIANT, ids, guard)
        extra["inputs_available_time"] = {"path": AVAILABLE_VARIANT, "records": len(ids), "sha256": file_sha256(out_dir / AVAILABLE_VARIANT)}
    guard.write_json(out_dir / "selection.manifest.json", selection)
    meta = {"schema_version": SUBSET_SCHEMA, "subset_name": name, "records": len(ids), "dataset_id": manifest.get("dataset_id"),
            "source_library": manifest.get("source_library"), "profile": manifest.get("profile"),
            "contract_lock_sha256": manifest["contract_lock_sha256"],
            "inputs": {"path": "input.jsonl", "records": len(ids), "sha256": file_sha256(out_dir / "input.jsonl")},
            "private_labels": {"path": "private_labels.jsonl", "records": len(ids), "sha256": file_sha256(out_dir / "private_labels.jsonl"),
                               "restricted": True},
            "stays": len({selection["stays"][sid] for sid in ids}), **extra}
    guard.write_json(out_dir / "manifest.json", meta)
    return meta


def _mix(rows, key):
    return dict(sorted(Counter(str(r["task_tags"].get(key)) for r in rows).items()))


class _Split:
    """Labels, provenance and stay / hospital maps of one split, loaded once for every subset."""

    def __init__(self, dataset_root, split, progress):
        self.root, self.split = dataset_root, split
        self.manifest = _dataset_manifest(dataset_root)
        if self.manifest.get("profile") != PROFILE:
            raise ValueError(f"dataset profile {self.manifest.get('profile')!r} is not {PROFILE!r}")
        self.guard = WriteGuard()
        self.guard.check(dataset_root)
        self.labels = {r["sample_id"]: r for r in _read(dataset_root / split / "private_labels.jsonl")}
        provenance = {r["sample_id"]: r for r in _read(dataset_root / "restricted/sample_provenance.jsonl") if r["sample_id"] in self.labels}
        self.stays = {sid: provenance[sid]["stay_key"] for sid in self.labels}
        library = self.manifest.get("source_library")
        self.hospitals = {sid: self.labels[sid]["task_tags"].get("hospital") for sid in self.labels} if library == "eicu" else None
        self.time_ids = [sid for sid in self.labels if self.labels[sid]["label"]["origin_type"] == "time"]
        self.decision_ids = [sid for sid in self.labels if self.labels[sid]["label"]["origin_type"] == "post_decision"]
        progress(f"{split}: {len(self.time_ids)} time origins, {len(self.decision_ids)} post-decision origins, {len(set(self.stays.values()))} stays")

    def write(self, name, ids, selection):
        selection = dict(selection, selected=len(ids), stays={s: self.stays[s] for s in ids})
        _write_subset(self.guard, self.root, self.split, name, ids, self.labels, self.manifest, selection)
        return {"dir": str(self.root / name), "origins": len(ids),
                "with_decision": sum(1 for s in ids if self.labels[s]["label"]["next_decision"]["status"] == "DECISION")}

    def mix(self, ids, keys):
        rows = [self.labels[s] for s in ids]
        return {k: _mix(rows, k) for k in keys}


def _time_natural(sp, *, natural_origins, hospital_share_cap, **_):
    ids = _capped_sample(sp.time_ids, natural_origins, per_stay=1, stays=sp.stays, seed=NATURAL_SEED,
                         cluster_of=sp.hospitals, cluster_cap=hospital_share_cap if sp.hospitals else None)
    return sp.write(f"{sp.split}_time_natural_{natural_origins}", ids,
                    {"rule": "time origins, one per stay, natural distribution; eICU hospital share cap", "seed": NATURAL_SEED,
                     "hospital_share_cap": hospital_share_cap if sp.hospitals else None,
                     "mix": sp.mix(ids, ("activity_bin", "running_group", "next_decision_status", "future_decisions_bin"))})


def _time_allstays(sp, **_):
    ids = _capped_sample(sp.time_ids, len(set(sp.stays.values())), per_stay=1, stays=sp.stays, seed=ALLSTAYS_SEED)
    return sp.write(f"{sp.split}_time_allstays", ids,
                    {"rule": "one time origin for every stay of the split (no hospital cap)", "seed": ALLSTAYS_SEED,
                     "mix": sp.mix(ids, ("activity_bin", "running_group", "next_decision_status", "future_decisions_bin"))})


def _time_stratified(sp, *, per_cell, cell_per_stay, **_):
    cells = defaultdict(list)
    for sid in sp.time_ids:
        t = sp.labels[sid]["task_tags"]
        cells[(t["activity_bin"], t["running_group"])].append(sid)
    ids, report = [], {}
    for cell, members in sorted(cells.items()):
        picked = _capped_sample(members, per_cell, per_stay=cell_per_stay, stays=sp.stays, seed=STRATIFIED_SEED)
        ids += picked
        report["|".join(cell)] = {"available": len(members), "selected": len(picked), "short": len(picked) < per_cell}
    out = sp.write(f"{sp.split}_time_stratified", ids,
                   {"rule": f"time origins, ≥{per_cell} per (activity_bin × running_group) cell where available, ≤{cell_per_stay} per stay per cell",
                    "seed": STRATIFIED_SEED, "cells": report})
    return dict(out, cells=len(report), short_cells=sum(1 for c in report.values() if c["short"]))


def _decision(sp, *, decision_origins, decision_per_stay, hospital_share_cap, **_):
    ids = _capped_sample(sp.decision_ids, decision_origins, per_stay=decision_per_stay, stays=sp.stays, seed=DECISION_SEED,
                         cluster_of=sp.hospitals, cluster_cap=hospital_share_cap if sp.hospitals else None)
    return sp.write(f"{sp.split}_decision_{decision_origins}", ids,
                    {"rule": f"post-decision origins, ≤{decision_per_stay} per stay", "seed": DECISION_SEED,
                     "mix": sp.mix(ids, ("next_decision_status", "next_action_type", "running_group"))})


BUILDERS = {"time_natural": _time_natural, "time_stratified": _time_stratified, "decision": _decision, "time_allstays": _time_allstays}
SUBSET_KINDS = tuple(BUILDERS)


def build_subsets(*, dataset_root, split="test", natural_origins=1000, decision_origins=1000, decision_per_stay=2,
                     hospital_share_cap=0.10, per_cell=60, cell_per_stay=1, only=None, progress=print):
    """Build the evaluation subsets; ``only`` (a subset of SUBSET_KINDS) adds subsets to an already published dataset."""
    kinds = tuple(only) if only else SUBSET_KINDS
    unknown = set(kinds) - set(SUBSET_KINDS)
    if unknown:
        raise ValueError(f"unknown subset kinds {sorted(unknown)}; choose from {SUBSET_KINDS}")
    sp = _Split(Path(dataset_root).resolve(strict=True), split, progress)
    params = {"natural_origins": natural_origins, "decision_origins": decision_origins, "decision_per_stay": decision_per_stay,
              "hospital_share_cap": hospital_share_cap, "per_cell": per_cell, "cell_per_stay": cell_per_stay}
    return {kind: BUILDERS[kind](sp, **params) for kind in kinds}


__all__ = ["SUBSET_KINDS", "SUBSET_SCHEMA", "build_subsets"]
