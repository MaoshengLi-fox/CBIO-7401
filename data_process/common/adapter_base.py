"""Base class shared by the three library adapters.

An adapter answers one question — how this library's raw rows become unified timeline
events — through six iterators (stays, medication, physiology, labs, fluids,
ventilation).  Every decision that is *not* row-level normalisation (what is a start,
a titration, an interruption, whether a dose is available) is delegated to
``timeline.py`` / ``dose.py`` so the three libraries cannot drift apart.
"""

from __future__ import annotations

from collections import Counter
import csv
import gzip
from pathlib import Path

from .dose import DoseStandardizer
from .fluids import FluidClassifier
from .labpanel import LabPanel
from .timeline import interval_events, medication_event
from .util import file_sha256, stable_fraction


def weight_kg(value):
    """Body weight in kg from a raw value; SICdb stores grams (dev build: 45,000–160,000), others kilograms."""
    if value is None:
        return None
    try:
        w = float(value)
    except (TypeError, ValueError):
        return None
    if w > 400:          # grams
        w = w / 1000.0
    return w if 20 <= w <= 400 else None


def height_cm(value):
    return value if value is not None and 100 <= value <= 250 else None


def open_table(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def header_of(path):
    with open_table(path) as f:
        return next(csv.reader(f))


class TimelineAdapter:
    library = ""
    tables: tuple = ()
    required: dict = {}

    def __init__(self, source_root, identity, config, *, classifier=None):
        self.root = Path(source_root).resolve(strict=True)
        self.identity, self.config = identity, config
        self.classifier = classifier                 # DrugClassifier (ATC via the frozen KB + names)
        self.standardizer = DoseStandardizer()
        self.fluids = FluidClassifier()
        self.labs = LabPanel()
        self.audit, self.sources = Counter(), {}

    # ---- raw access -------------------------------------------------------------------------
    def table_path(self, table):
        raise NotImplementedError

    def preflight(self):
        """Check that every table exists with the required columns → {table: {path, bytes, fields}}."""
        result = {}
        for table in self.tables:
            path = self.table_path(table)
            if path is None or not Path(path).is_file():
                raise FileNotFoundError(f"Missing {self.library} table: {table}")
            fields = header_of(path)
            missing = self.required.get(table, set()) - set(fields)
            if missing:
                raise ValueError(f"Missing columns in {self.library} {table}: {sorted(missing)}")
            result[table] = {"path": str(path), "bytes": Path(path).stat().st_size, "fields": fields}
        return result

    def read_rows(self, table, path, *, dict_rows=True):
        path = Path(path)
        meta = {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path), "rows_read": 0, "scan_complete": False}
        self.sources[table] = meta
        with open_table(path) as f:
            reader = csv.DictReader(f) if dict_rows else csv.reader(f)
            if not dict_rows:
                next(reader, None)   # header
            for row in reader:
                meta["rows_read"] += 1
                yield row
            meta["scan_complete"] = True

    def rows(self, table):
        yield from self.read_rows(table, self.table_path(table))

    def select_stays(self, eligible, max_stays):
        """Deterministic cohort subset: order by a seeded hash of the stay key, take the first ``max_stays``."""
        self.audit["stays:eligible"] = len(eligible)
        eligible.sort(key=lambda s: stable_fraction(self.config.split_seed + "\0cohort", s["stay_key"]))
        selected = eligible[:max_stays] if max_stays else eligible
        self.audit["stays:selected"] = len(selected)
        return selected

    # ---- shared conversions -----------------------------------------------------------------
    def drug_class(self, concept_id, name):
        if self.classifier is None:
            return None
        return self.classifier.classify(concept_id, name)

    def dose(self, rate_raw, unit_raw, *, concept_id, name, weight_kg):
        return self.standardizer.standardize(rate_raw, unit_raw, drug_class=self.drug_class(concept_id, name) or "other",
                                             weight_kg=weight_kg, drug_name=name)

    def emit_drug_events(self, stay_key, concept_id, name, records):
        """DrugRecords of one (stay, drug) → timeline medication / interruption events (the shared state machine)."""
        cls = self.drug_class(concept_id, name)
        for ev in interval_events(records, restart_gap_minutes=self.config.restart_gap_minutes,
                                  gap_tolerance_minutes=self.config.interval_gap_tolerance_minutes,
                                  rel_tol=self.config.rate_relative_tolerance, audit=self.audit,
                                  short_infusion_minutes=self.config.short_infusion_minutes):
            self.audit["timeline:" + ev["type"]] += 1
            yield medication_event(stay_key, ev, concept_id=concept_id, name=name, drug_class=cls)

    def within_bounds(self, target, value):
        low, high = self.config.physiology_bounds[target]
        if low <= value <= high:
            return True
        self.audit["physiology:outside_bounds:" + target] += 1
        return False

    # ---- interface ---------------------------------------------------------------------------
    def iter_stays(self, max_stays=None):
        raise NotImplementedError

    def iter_medication_events(self, stays):
        raise NotImplementedError

    def iter_physiology(self, stays):
        raise NotImplementedError

    def iter_context(self, stays):
        """Lab panel events (and sparse glucose targets drawn from the lab tables)."""
        return iter(())

    def iter_fluids(self, stays):
        """Fluid events not already emitted during the medication pass."""
        return iter(())

    def iter_ventilation(self, stays):
        return iter(())

    def fill_icu_unit(self, stays):
        """Called once the cohort is selected, before the event passes (e.g. SICdb unitlog)."""
        return None

    def annotate_stays(self, stays):
        """Called after the medication pass (e.g. eICU hospital dose-availability quality)."""
        return None


__all__ = ["TimelineAdapter", "header_of", "height_cm", "open_table", "weight_kg"]
