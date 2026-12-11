"""Stage timelines to SQLite, cut samples, publish a dataset directory (``docs/DATA_PIPELINE.md``).

Staging: raw tables → canonical SQLite timeline per stay (library adapter), identity resolution, dose standardisation
and the shared dose bins (defined by the MIMIC train split).  Publishing: ``cut.build_samples`` per stay, contract
validation (contract-invalid origins are skipped and audited; more than ``MAX_INVALID_SHARE`` fails the build), split
files, restricted provenance, the library drug-KB overlay, audits and the contract lock.  Evaluation splits (val / test)
also get ``input.available_time.jsonl``: the same origins rendered with charting-time visibility, for the real-time
sensitivity analysis.
"""

from collections import Counter
from contextlib import ExitStack
import json
import sqlite3
import time
from pathlib import Path

from . import contract as C
from .build_config import BuildConfig
from .cut import build_samples
from .dose import DoseBins
from .identity import DrugIdentity
from .lock import dataset_lock
from .safety import WriteGuard, check_disjoint, protected_fingerprint
from .tags import DrugClassifier, tag_summary
from .util import ROOT, file_sha256, json_text, rxphys_root

DOSE_BINS_FILE = "dose_bins_v7.json"
DOSE_EVENT_TYPES = ("INFUSION_START", "TITRATE")   # events carrying a running rate (STOP carries the rate before)
AVAILABLE_VARIANT = "input.available_time.jsonl"
MAX_INVALID_SHARE = 0.001        # contract-invalid origins are skipped and audited; more than this share fails the build
MAX_INVALID_LOGGED = 2000


def artifact(path, records=None):
    row = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    if records is not None:
        row["records"] = records
    return row


def code_hashes():
    """Builder code bound into every dataset lock: common/ + the library packages + shared configs."""
    base = ROOT / "data_process"
    paths = []
    for part in ("common", "mimic", "eicu", "sicdb", "configs"):
        paths += sorted((base / part).glob("*.py")) + sorted((base / part).glob("*.json"))
    return {str(p.relative_to(ROOT)): file_sha256(p) for p in paths if p.is_file()}


def library_package(source):
    """``data_process.<source>``: exposes ``Adapter`` and ``load_aliases``."""
    import importlib
    return importlib.import_module(f"data_process.{source}")


def make_adapter(config, source_root, identity, *, classifier=None, work_root=None):
    package = library_package(config.source)
    kwargs = {"classifier": classifier}
    if config.source == "mimic":
        kwargs["work_root"] = work_root
    return package.Adapter(source_root, identity, config, **kwargs)


def event_iterators(adapter, stays, config):
    """(label, iterator) pairs staged into the canonical store, in order."""
    pairs = [("medication", adapter.iter_medication_events(stays)), ("physiology", adapter.iter_physiology(stays)),
             ("laboratory", adapter.iter_context(stays))]
    if config.include_fluids:
        pairs.append(("fluid", adapter.iter_fluids(stays)))
    if config.include_ventilation:
        pairs.append(("ventilation", adapter.iter_ventilation(stays)))
    return pairs


def _connect(db_path, *, readonly=False):
    # No-lock VFS: single-writer staging that also works on mounted volumes without POSIX locks.
    mode = "?mode=ro&vfs=unix-none" if readonly else "?vfs=unix-none"
    return sqlite3.connect(f"file:{Path(db_path).as_posix()}{mode}", uri=True)


def stage(adapter, config, db_path, guard, *, max_stays, progress):
    guard.check(db_path)
    connection = _connect(db_path)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA cache_size=-32768")
        connection.execute("CREATE TABLE stays (stay_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, stay_key TEXT NOT NULL, t REAL NOT NULL, payload TEXT NOT NULL)")
        connection.execute("CREATE INDEX events_stay_time ON events(stay_key, t, id)")
        stays = {s["stay_key"]: s for s in adapter.iter_stays(max_stays)}
        if not stays:
            raise ValueError("No eligible ICU stays")
        progress(f"Selected {len(stays)} ICU stays")
        adapter.fill_icu_unit(stays)
        count, batch, notice = 0, [], time.monotonic()
        for label, iterator in event_iterators(adapter, stays, config):
            progress(f"Reading {label} events")
            for event in iterator:
                batch.append((event["stay_key"], event["t"], json_text(event)))
                count += 1
                if len(batch) >= 20000:
                    connection.executemany("INSERT INTO events(stay_key,t,payload) VALUES (?,?,?)", batch)
                    connection.commit()
                    batch.clear()
                if time.monotonic() - notice >= 30:
                    progress(f"Staged {count} events")
                    notice = time.monotonic()
            if label == "medication":
                adapter.annotate_stays(stays)   # e.g. eICU hospital dose-availability quality (needs the medication pass)
        if batch:
            connection.executemany("INSERT INTO events(stay_key,t,payload) VALUES (?,?,?)", batch)
        # stays are written last: adapters may annotate them during the event passes
        for key, stay in stays.items():
            connection.execute("INSERT INTO stays VALUES (?, ?)", (key, json_text(stay)))
        connection.commit()
        return stays, count
    finally:
        connection.close()


def load_dose_bins(config, rx, progress):
    """Shared per-drug dose bins (defined by the MIMIC train split); empty when not available yet."""
    if not config.dose_bins_path:
        return None
    path = Path(config.dose_bins_path)
    path = path if path.is_absolute() else rx / path
    bins = DoseBins.load(path) if path.is_file() else DoseBins()
    if not bins.cuts:
        progress(f"dose bins not available at {path}; dose_bin tags will be 'unknown' (build MIMIC first or run `dose-bins`)")
    return bins


def dataset_contract(config, plan):
    from rxphys.contract import jab as V
    return {"profile": V.PROFILE, "contract_version": V.CONTRACT_VERSION, "dataset_schema": V.DATASET_SCHEMA,
            "input_schema": V.INPUT_SCHEMA, "label_schema": V.LABEL_SCHEMA, "task_tags_schema": V.TAG_SCHEMA,
            "task": "ICU world-model benchmark: T1 next decision / T2 physiology given realised decisions (causal) / T3 joint rollout",
            "targets": list(V.TARGET_ORDER), "sparse_targets": list(V.SPARSE_TARGETS),
            "prediction_knots_hours": list(V.PREDICTION_GRID_HOURS),
            "decision_time_bins_minutes": [list(b) for b in V.DECISION_TIME_BINS_MINUTES],
            "decision_actions": list(V.DECISION_ACTIONS), "label_member_actions": list(V.LABEL_MEMBER_ACTIONS),
            "decision": "regimen difference over a decision window (cut.decisions); any non-empty difference is a decision",
            "decision_window_minutes": config.decision_window_minutes, "rate_change_tolerance": config.rate_relative_tolerance,
            "origins": {"time": f"{config.origins_time_per_stay} per stay, uniform in [min_history, exit - min_post_cutoff]; "
                                "an origin inside an open decision window moves to the window end",
                        "post_decision": f"up to {config.origins_decision_per_stay} decision cutoffs per stay",
                        "seed": config.origin_seed, "min_history_minutes": config.min_history_minutes,
                        "min_post_cutoff_minutes": config.min_post_cutoff_minutes},
            "visibility": {"main": config.visibility, "variant": AVAILABLE_VARIANT + " (val / test): charting / entry-time visibility"},
            "history_context": ["infusion events (start / stop / titrate with rates)", "boluses", "interruptions", "fluids", "lab panel",
                                "ventilation state", "last completed decision", "running infusions", "hours since ICU admission"],
            "labels": {"next_decision": "T1 gold (status, time bin, members)", "future_decisions": "T2 conditioning / T3 gold",
                       "future_co_interventions": "boluses + fluids in the horizon (T2-co)",
                       "future_measurements": "eight targets over (t, min(t + 6 h, ICU exit)]"},
            "dose": {"standard_units": "configs/dose_units.json", "bins": config.dose_bins_path or "computed from the MIMIC train split"},
            "corpus_status": plan["corpus_status"], "source_library": config.source}


def build_dataset(*, source_root, resolver_path, output_root, work_root, config, max_stays=None, rxphys=None, dry_run=False, progress=print):
    rx = rxphys_root(rxphys)
    from rxphys.contract import jab as V
    from rxphys.drugkb.knowledge_base import load_frozen_drug_knowledge_base

    source_root, resolver_path = Path(source_root).resolve(strict=True), Path(resolver_path).resolve(strict=True)
    guard = WriteGuard((source_root, resolver_path))
    output_root, work_root = guard.check(output_root), guard.check(work_root)
    check_disjoint(source_root, output_root, work_root)
    for p in (output_root, work_root):
        if p.exists():
            raise FileExistsError(f"Run directory already exists: {p}")
    identity = DrugIdentity(resolver_path, config.source, aliases=library_package(config.source).load_aliases(), rxphys=rx)
    classifier = DrugClassifier(load_frozen_drug_knowledge_base(resolver_path.parent).evaluation_atc_properties())
    adapter = make_adapter(config, source_root, identity, classifier=classifier, work_root=work_root)
    dose_bins = load_dose_bins(config, rx, progress)
    tables = adapter.preflight()
    plan = {"profile": V.PROFILE, "dataset_schema": V.DATASET_SCHEMA, "config": config.to_dict(), "source_tables": tables,
            "output_root": str(output_root), "work_root": str(work_root), "max_stays": max_stays,
            "corpus_status": "subset" if max_stays else "complete_source"}
    if dry_run:
        return dict(plan, dry_run=True)
    before = protected_fingerprint(rx)
    code_before = code_hashes()
    guard.mkdir_new(work_root)
    guard.write_json(work_root / "run_plan.json", plan)
    try:
        store = work_root / "canonical.sqlite"
        stays, staged = stage(adapter, config, store, guard, max_stays=max_stays, progress=progress)
        if (dose_bins is None or not dose_bins.cuts) and config.source == "mimic":
            dose_bins = dose_bins_from_store(store, stays, config)
            guard.write_json(work_root / DOSE_BINS_FILE, dose_bins.to_payload(source="jab_mimic_v7_train", dataset_id=config.dataset_id))
            progress(f"Dose bins computed for {len(dose_bins.cuts)} drug identities from the training split")
        guard.write_json(work_root / "ingest_audit.json", {"counts": dict(adapter.audit), "sources": adapter.sources,
                                                           "identity": dict(identity.audit)})
        guard.mkdir_new(output_root)
        for name in ("train", "val", "test", "restricted", "audit"):
            guard.mkdir_new(output_root / name)
        splits_ = ("train", "val", "test")
        counts = {s: Counter() for s in splits_}
        split_stays, split_patients = {s: set() for s in splits_}, {s: set() for s in splits_}
        assignments, hospitals, tag_rows = {}, {}, {s: [] for s in splits_}
        total, episode_index = 0, {s: 0 for s in splits_}
        variant_splits = ("val", "test") if config.write_available_variant else ()
        with ExitStack() as stack:
            public = {s: stack.enter_context(guard.open_new(output_root / s / "input.jsonl")) for s in splits_}
            labels = {s: stack.enter_context(guard.open_new(output_root / s / "private_labels.jsonl")) for s in splits_}
            variant = {s: stack.enter_context(guard.open_new(output_root / s / AVAILABLE_VARIANT)) for s in variant_splits}
            assignment = stack.enter_context(guard.open_new(output_root / "restricted/patient_split_assignments.jsonl"))
            provenance_file = stack.enter_context(guard.open_new(output_root / "restricted/sample_provenance.jsonl"))
            invalid_file = stack.enter_context(guard.open_new(output_root / "audit/invalid_origins.jsonl"))
            invalid = Counter()
            connection = _connect(store, readonly=True)
            stack.callback(connection.close)
            notice = time.monotonic()
            for n, (key, stay) in enumerate(sorted(stays.items())):
                split = config.split(stay["patient_key"])
                if stay["patient_key"] not in assignments:
                    assignments[stay["patient_key"]] = split
                    assignment.write(json_text({"patient_key": stay["patient_key"], "split": split}) + "\n")
                events = [json.loads(row[0]) for row in connection.execute("SELECT payload FROM events WHERE stay_key=? ORDER BY t,id", (key,))]
                hospital = hospitals.setdefault(stay["hospital_key"], Counter())
                hospital["selected_stays"] += 1
                c = counts[split]
                c["stays_selected"] += 1
                if any(e["kind"] == C.KIND_MEDICATION for e in events):
                    c["stays_with_medication_events"] += 1
                produced = 0
                for record, private, provenance, available in build_samples(stay, events, config, config.dataset_id, classifier, dose_bins,
                                                                               with_available=split in variant_splits):
                    private["episode_index"] = episode_index[split]
                    try:
                        V.validate_input_record(record)
                        V.validate_label(private)
                        if available is not None:
                            V.validate_input_record(available)
                    except ValueError as exc:
                        reason = str(exc).split(":")[0][:80]
                        invalid[reason] += 1
                        if sum(invalid.values()) <= MAX_INVALID_LOGGED:
                            invalid_file.write(json_text({"stay_key": key, "sample_id": record["sample_id"], "origin_minute": provenance["origin_minute"],
                                                          "origin_type": provenance["origin_type"], "error": str(exc)[:300]}) + "\n")
                        continue
                    public[split].write(json_text(record) + "\n")
                    labels[split].write(json_text(private) + "\n")
                    if available is not None:
                        variant[split].write(json_text(available) + "\n")
                    provenance["split"] = split
                    provenance_file.write(json_text(provenance) + "\n")
                    tag_rows[split].append(private["task_tags"])
                    label, tags = private["label"], private["task_tags"]
                    c["records"] += 1
                    c["origin:" + label["origin_type"]] += 1
                    c["next:" + label["next_decision"]["status"]] += 1
                    c["future_decisions:" + tags["future_decisions_bin"]] += 1
                    for m in label["next_decision"]["members"]:
                        c["next_member_action:" + m["action"]] += 1
                    c["measured_targets:" + str(sum(1 for g in label["future_measurements"] if g["observations"]))] += 1
                    hospital["origins"] += 1
                    total += 1
                    produced += 1
                if produced:
                    episode_index[split] += 1
                    split_stays[split].add(key)
                    split_patients[split].add(stay["patient_key"])
                if time.monotonic() - notice >= 30:
                    progress(f"Built {total} origins from {n + 1} stays")
                    notice = time.monotonic()
        if total == 0:
            raise ValueError("No origins were produced; inspect ingest_audit.json")
        n_invalid = sum(invalid.values())
        if n_invalid > MAX_INVALID_SHARE * (total + n_invalid):
            raise ValueError(f"{n_invalid} contract-invalid origins (> {MAX_INVALID_SHARE:.1%}); see audit/invalid_origins.jsonl: {dict(invalid.most_common(5))}")
        if n_invalid:
            progress(f"skipped {n_invalid} contract-invalid origins (audit/invalid_origins.jsonl): {dict(invalid.most_common(5))}")
        splits = {}
        for split in splits_:
            c = counts[split]
            meta = {"schema_version": V.DATASET_SCHEMA, "split": split, "records": c["records"],
                    "stays": len(split_stays[split]), "patients": len(split_patients[split]),
                    "inputs": dict(artifact(output_root / split / "input.jsonl", c["records"]), path=f"{split}/input.jsonl", restricted=False),
                    "private_labels": dict(artifact(output_root / split / "private_labels.jsonl", c["records"]), path=f"{split}/private_labels.jsonl", restricted=True),
                    "audit": {k: v for k, v in sorted(c.items()) if k != "records"},
                    "task_tags": {"schema_version": V.TAG_SCHEMA, "summary": tag_summary(tag_rows[split])},
                    "source_library": config.source, "profile": V.PROFILE}
            if split in variant_splits:
                meta["inputs_available_time"] = dict(artifact(output_root / split / AVAILABLE_VARIANT, c["records"]),
                                                     path=f"{split}/{AVAILABLE_VARIANT}", restricted=False)
            guard.write_json(output_root / split / "manifest.json", meta)
            splits[split] = meta
        if dose_bins is not None and dose_bins.cuts:
            guard.write_json(output_root / DOSE_BINS_FILE, dose_bins.to_payload(source="jab_mimic_v7_train" if config.source == "mimic" else config.dose_bins_path,
                                                                                 dataset_id=config.dataset_id))
        overlay = identity.write_library_kb(output_root / "drugkb")
        with guard.open_new(output_root / "audit/drug_mapping.jsonl") as f:
            for row in identity.mapping_audit():
                f.write(json_text(row) + "\n")
        contract = dataset_contract(config, plan)
        guard.write_json(output_root / "audit/compatibility.json", contract)
        audit = {"selected_stays": len(stays), "selected_patients": len(assignments), "staged_events": staged, "origins": total,
                 "invalid_origins_skipped": n_invalid, "invalid_reasons": dict(invalid),
                 "source_counts": dict(adapter.audit), "identity_counts": dict(identity.audit),
                 "split_counts": {s: dict(c) for s, c in counts.items()},
                 "hospitals": {k: dict(v) for k, v in sorted(hospitals.items())},
                 "incomplete_sources": [k for k, v in adapter.sources.items() if not v["scan_complete"]]}
        guard.write_json(output_root / "audit/cohort.json", audit)
        if code_hashes() != code_before:
            raise RuntimeError("Pipeline code changed during build")
        after = protected_fingerprint(rx)
        if before != after:
            raise RuntimeError("Protected MIMIC artifacts changed during build")
        files = {str(p.relative_to(output_root)): artifact(p) for p in sorted(output_root.rglob("*")) if p.is_file()}
        build = {"config": config.to_dict(), "sources": adapter.sources, "code_sha256": code_before,
                 "frozen_resolver": {"path": str(resolver_path), "sha256": identity.resolver.sha256, "version": identity.resolver.resolver_version},
                 "overlay_resolver": overlay, "protected_fingerprint": after, "files": files,
                 "subsets": "each <subset>/manifest.json binds contract_lock_sha256 of this lock (data_process.common.subsets)"}
        lock = dataset_lock(output_root, rx=rx, dataset_id=config.dataset_id, source_library=config.source, contract=contract,
                            build=build, splits=splits_, resolver_path=output_root / "drugkb/medication_resolver.json",
                            kb_dir=output_root / "drugkb")
        guard.write_json(output_root / "contract_lock.json", lock)
        manifest = {"schema_version": V.DATASET_SCHEMA, "status": "complete", "profile": V.PROFILE, "dataset_id": config.dataset_id,
                    "source_library": config.source, "event_scope": config.event_scope,
                    "corpus_status": plan["corpus_status"], "config": config.to_dict(),
                    "splits": splits, "sources": adapter.sources, "medication_resolver": overlay,
                    "dose_bins": artifact(output_root / DOSE_BINS_FILE) if (output_root / DOSE_BINS_FILE).is_file() else None,
                    "contract_lock_sha256": file_sha256(output_root / "contract_lock.json"),
                    "canonical_store": {"path": str(store), **artifact(store)}}
        guard.write_json(output_root / "manifest.json", manifest)
        progress(f"Published {total} origins to {output_root}")
        return {"output_root": str(output_root), "records": total, "splits": {s: c["records"] for s, c in counts.items()}}
    except Exception as exc:
        guard.write_json(work_root / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "message": str(exc)})
        raise


def dose_bins_from_store(db_path, stays, config, min_count=50):
    """Per-drug quantile cut points of the standardised rate over the running-rate events of training-split stays."""
    connection = _connect(db_path, readonly=True)
    try:
        pairs = []
        for key, stay in stays.items():
            if config.split(stay["patient_key"]) != "train":
                continue
            for (payload,) in connection.execute("SELECT payload FROM events WHERE stay_key=?", (key,)):
                e = json.loads(payload)
                if e.get("kind") == C.KIND_MEDICATION and e.get("event_type") in DOSE_EVENT_TYPES and e.get("dose_available"):
                    pairs.append((e["concept_id"], (e.get("dose") or {}).get("rate_std")))
    finally:
        connection.close()
    return DoseBins(DoseBins.compute(pairs, min_count=min_count))


def recompute_dose_bins(*, work_root, dataset_root, min_count=50, progress=print):
    """``dose-bins``: re-derive the cut points from a staged MIMIC build and write <dose bins>.recomputed.json next to the dataset."""
    work_root, dataset_root = Path(work_root).resolve(strict=True), Path(dataset_root).resolve(strict=True)
    guard = WriteGuard()
    guard.check(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    config = BuildConfig.from_manifest(manifest["config"])
    connection = _connect(work_root / "canonical.sqlite", readonly=True)
    try:
        stays = {k: json.loads(v) for k, v in connection.execute("SELECT stay_key, payload FROM stays")}
    finally:
        connection.close()
    bins = dose_bins_from_store(work_root / "canonical.sqlite", stays, config, min_count=min_count)
    out = dataset_root / DOSE_BINS_FILE.replace(".json", ".recomputed.json")
    guard.write_json(out, bins.to_payload(source=f"{manifest['dataset_id']}_train_recomputed", dataset_id=manifest["dataset_id"]))
    progress(f"Wrote {len(bins.cuts)} drug cut points to {out}")
    return {"path": str(out), "drugs": len(bins.cuts)}


__all__ = ["AVAILABLE_VARIANT", "DOSE_BINS_FILE", "build_dataset", "code_hashes", "dataset_contract", "dose_bins_from_store",
           "recompute_dose_bins"]
