"""MIMIC-IV 3.1 raw tables → unified stay timelines.

Medication truth is ``icu/inputevents`` (the eMAR covers 44 % of infusion stays and does not record
titrations).  ``inputevents`` rows are rate intervals — one ``DrugRecord`` each —
so the shared state machine applies unchanged; ``Drug Push`` / ``Bolus`` rows are boluses,
fluid / nutrition / blood-product order categories are fluid context, and
``procedureevents`` ventilation items give the ventilation spans.  Physiology and the lab
panel come from ``chartevents`` / ``labevents`` slices produced by ``prefilter.py``.

Time base: minutes from ``icustays.intime``; availability = ``storetime`` where present.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime
from pathlib import Path

from ..common.adapter_base import TimelineAdapter, weight_kg
from ..common.contract import GLUCOSE
from ..common.timeline import DrugRecord, fluid_event, lab_event, physiology_event, ventilation_event
from ..common.util import number
from .prefilter import prefilter

TABLES = {"icustays": "icu/icustays.csv.gz", "patients": "hosp/patients.csv.gz", "admissions": "hosp/admissions.csv.gz",
          "d_items": "icu/d_items.csv.gz", "inputevents": "icu/inputevents.csv.gz", "chartevents": "icu/chartevents.csv.gz",
          "procedureevents": "icu/procedureevents.csv.gz", "labevents": "hosp/labevents.csv.gz", "d_labitems": "hosp/d_labitems.csv.gz"}
REQUIRED = {
    "icustays": {"subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"},
    "patients": {"subject_id", "gender", "anchor_age"},
    "admissions": {"hadm_id", "admission_type", "admission_location", "race", "marital_status", "deathtime"},
    "inputevents": {"stay_id", "starttime", "endtime", "storetime", "itemid", "amount", "amountuom", "rate", "rateuom", "orderid",
                    "linkorderid", "ordercategoryname", "ordercategorydescription", "patientweight", "statusdescription"},
    "chartevents": {"stay_id", "charttime", "storetime", "itemid", "valuenum"},
    "procedureevents": {"stay_id", "starttime", "endtime", "itemid"},
    "labevents": {"hadm_id", "charttime", "storetime", "itemid", "valuenum", "valueuom"},
}
# chartevents itemid -> (target, source)
CHART_TARGETS = {
    220045: ("heart_rate", None),
    220050: ("blood_pressure.systolic", "invasive"), 220051: ("blood_pressure.diastolic", "invasive"), 220052: ("blood_pressure.mean", "invasive"),
    220179: ("blood_pressure.systolic", "noninvasive"), 220180: ("blood_pressure.diastolic", "noninvasive"), 220181: ("blood_pressure.mean", "noninvasive"),
    220277: ("oxygen_saturation", None), 220210: ("respiratory_rate", None),
    223762: ("body_temperature", None), 223761: ("body_temperature", "fahrenheit"),
    220621: (GLUCOSE, None), 225664: (GLUCOSE, None), 226537: (GLUCOSE, None),
}
# static body size charted once per stay (model-visible static_context)
STATIC_ITEMS = {226730: ("height_cm", 1.0), 226707: ("height_cm", 2.54), 226512: ("weight_kg", 1.0), 224639: ("weight_kg", 1.0)}
CONTINUOUS = {"Continuous Med", "Continuous IV"}
SINGLE = {"Drug Push": "IV_push", "Bolus": "IV_push", "Non Iv Meds": "other"}
FLUID_CATEGORIES = {"02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)", "07-Blood Products", "12-Parenteral Nutrition",
                    "13-Enteral Nutrition", "14-Oral/Gastric Intake", "15-Supplements", "16-Pre Admission/Non-ICU"}
VENT_ITEMS = {225792: "invasive", 225794: "noninvasive"}
# Diluent / carrier rows of a drug order (same orderid as the drug row): bookkeeping, not events.
CARRIER_LABELS = {"Solution", "Piggyback"}
ICU_EXIT_DEATH_TOLERANCE_MINUTES = 120.0


def _ts(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M")
        except ValueError:
            return None


class MimicTimelineAdapter(TimelineAdapter):
    library = "mimic"
    required = REQUIRED

    def __init__(self, source_root, identity, config, *, classifier=None, work_root=None):
        super().__init__(source_root, identity, config, classifier=classifier)
        self.work_root = Path(work_root) if work_root else None
        self.paths = {name: self.root / rel for name, rel in TABLES.items()}
        self.items = {}
        self.slices = {}
        self.stay_by_hadm = {}

    @property
    def tables(self):
        return list(TABLES)

    def table_path(self, table):
        return self.paths[table]

    def preflight(self):
        result = super().preflight()
        for row in self.read_rows("d_items", self.paths["d_items"]):
            self.items[row["itemid"]] = row
        return result

    # ---- stays --------------------------------------------------------------------------------
    def iter_stays(self, max_stays=None):
        patients = {r["subject_id"]: r for r in self.read_rows("patients", self.paths["patients"])}
        admissions = {r["hadm_id"]: r for r in self.read_rows("admissions", self.paths["admissions"])}
        eligible = []
        for row in self.read_rows("icustays", self.paths["icustays"]):
            intime, outtime = _ts(row["intime"]), _ts(row["outtime"])
            patient, admission = patients.get(row["subject_id"]), admissions.get(row["hadm_id"])
            age = number(patient["anchor_age"]) if patient else None
            if intime is None or outtime is None or patient is None or admission is None or age is None or age < self.config.min_age:
                self.audit["stays:excluded_age_or_window"] += 1
                continue
            exit_minute = (outtime - intime).total_seconds() / 60
            if exit_minute < self.config.min_icu_minutes:
                self.audit["stays:excluded_age_or_window"] += 1
                continue
            death = _ts(admission.get("deathtime"))
            died = death is not None and abs((death - outtime).total_seconds()) / 60 <= ICU_EXIT_DEATH_TOLERANCE_MINUTES
            eligible.append({
                "stay_key": "mimic:" + row["stay_id"], "patient_key": "mimic:" + row["subject_id"], "admission_key": "mimic:" + row["hadm_id"],
                "hospital_key": "mimic:bidmc", "exit_minute": exit_minute, "exit_type": "DEATH" if died else "ICU_TRANSFER",
                "intime": row["intime"], "hadm_id": row["hadm_id"], "stay_id": row["stay_id"], "weight_kg": None, "height_cm": None, "site": {},
                "static_context": {"age": min(90, int(age)), "gender": (patient.get("gender") or "UNKNOWN").strip() or "UNKNOWN",
                                   "race": (admission.get("race") or "UNKNOWN").strip() or "UNKNOWN",
                                   "marital_status": (admission.get("marital_status") or "UNKNOWN").strip() or "UNKNOWN",
                                   "admission_type": (admission.get("admission_type") or "UNKNOWN").strip() or "UNKNOWN",
                                   "admission_location": (admission.get("admission_location") or "UNKNOWN").strip() or "UNKNOWN",
                                   "icu_unit": (row.get("first_careunit") or "UNKNOWN").strip() or "UNKNOWN"}})
        selected = self.select_stays(eligible, max_stays)
        self.stay_by_hadm = {s["hadm_id"]: s for s in selected}
        return selected

    # ---- slices -------------------------------------------------------------------------------
    def _slice(self, table, stays, *, key_column, items=None, item_column=None):
        """Read a big table through a prefiltered slice (or stream it when prefiltering is off)."""
        path = self.paths[table]
        if self.config.mimic_prefilter and self.work_root is not None:
            target = self.work_root / "prefilter" / f"{table}.csv"
            if table not in self.slices:
                target.parent.mkdir(parents=True, exist_ok=True)
                keys = [s["hadm_id"] for s in stays.values()] if key_column == "hadm_id" else [s["stay_id"] for s in stays.values()]
                self.slices[table] = prefilter(path, target, key_column=key_column, keys=keys, item_column=item_column, items=items,
                                               tolerate_truncated=self.config.mimic_tolerate_truncated)
                self.sources[table] = {"path": str(path), "bytes": path.stat().st_size, "sha256": self.slices[table]["source_sha256"],
                                       "rows_read": self.slices[table]["rows"], "scan_complete": not self.slices[table]["source_truncated"],
                                       "prefilter": self.slices[table]}
            with open(target, "r", encoding="utf-8", newline="") as f:
                yield from csv.DictReader(f)
            return
        wanted = {s["hadm_id"] for s in stays.values()} if key_column == "hadm_id" else {s["stay_id"] for s in stays.values()}
        item_set = None if items is None else {str(i) for i in items}
        for row in self.read_rows(table, path):
            if row[key_column] in wanted and (item_set is None or row[item_column] in item_set):
                yield row

    def _stay_for(self, row, stays):
        if "stay_id" in row and row["stay_id"]:
            return stays.get("mimic:" + row["stay_id"])
        return self.stay_by_hadm.get(row.get("hadm_id", ""))

    def _minutes(self, stay, text):
        t, origin = _ts(text), _ts(stay["intime"])
        return None if t is None or origin is None else (t - origin).total_seconds() / 60

    # ---- medication + fluids from inputevents ----------------------------------------------------
    def iter_medication_events(self, stays):
        records = defaultdict(list)
        names = {}
        rows = [(row, stay) for row in self._slice("inputevents", stays, key_column="stay_id") if (stay := self._stay_for(row, stays)) is not None]
        # orders with a resolvable drug row: their other rows (Solution, NaCl 0.9%, Dextrose 5% …) are carriers, not events
        drug_orders = set()
        for row, _ in rows:
            label = self.items.get(row["itemid"], {}).get("label", "")
            if label not in CARRIER_LABELS and row.get("ordercategoryname", "") not in FLUID_CATEGORIES and self.identity.resolve(label)[0] is not None:
                drug_orders.add(row["orderid"])
        lower = -float(self.config.pre_admission_history_minutes)
        for row, stay in rows:
            item = self.items.get(row["itemid"], {})
            label = item.get("label", "")
            start, end = self._minutes(stay, row["starttime"]), self._minutes(stay, row["endtime"])
            if start is None:
                self.audit["inputevents:invalid_time"] += 1
                continue
            if label in CARRIER_LABELS or (row["orderid"] in drug_orders and self.identity.resolve(label)[0] is None):
                self.audit["inputevents:carrier_row_skipped"] += 1
                continue
            category = row.get("ordercategoryname", "")
            if category in FLUID_CATEGORIES:
                if self.config.include_fluids:
                    yield from self._fluid(stay, row, label, start, end)
                continue
            concept, name, status = self.identity.resolve(label)
            if concept is None:
                if status == "non_medication" and self.config.include_fluids:
                    yield from self._fluid(stay, row, label, start, end)
                else:
                    self.audit["inputevents:" + status] += 1
                continue
            desc = row.get("ordercategorydescription", "")
            weight = weight_kg(number(row.get("patientweight")))
            if weight:
                stay["weight_kg"] = stay.get("weight_kg") or weight
            if desc in CONTINUOUS:
                rate, unit = number(row.get("rate")), (row.get("rateuom") or "").strip()
                if rate is None or rate < 0 or end is None or end <= start:
                    self.audit["inputevents:invalid_rate_or_interval"] += 1
                    continue
                if end <= lower or start >= stay["exit_minute"]:
                    self.audit["inputevents:outside_window"] += 1
                    continue
                dose = self.dose(rate, unit, concept_id=concept, name=name, weight_kg=weight or stay.get("weight_kg"))
                self.audit["inputevents:" + ("dose_available" if dose["dose_available"] else "dose_unavailable:" + str(dose["reason"]))] += 1
                records[(stay["stay_key"], concept)].append(DrugRecord(start=start, end=min(end, stay["exit_minute"]),
                                                                       rate=dose["rate_std"] if dose["dose_available"] else rate,
                                                                       single_dose=False, row_id=row["orderid"], dose=dose))
            elif desc in SINGLE:
                amount = number(row.get("amount"))
                if amount is None or amount <= 0 or not lower <= start < stay["exit_minute"]:
                    self.audit["inputevents:bolus_skipped"] += 1
                    continue
                records[(stay["stay_key"], concept)].append(DrugRecord(start=start, end=None, rate=None, single_dose=True, row_id=row["orderid"],
                                                                       amount=amount, amount_unit=(row.get("amountuom") or "").strip(), route=SINGLE[desc]))
            else:
                self.audit["inputevents:unknown_category"] += 1
                continue
            names[concept] = name
        for (stay_key, concept), recs in records.items():
            yield from self.emit_drug_events(stay_key, concept, names[concept], recs)

    def _fluid(self, stay, row, label, start, end):
        category = self.fluids.classify(label) or "other_fluid"
        if not 0 <= start < stay["exit_minute"]:
            self.audit["fluid:outside_window"] += 1
            return
        rate, unit = number(row.get("rate")), (row.get("rateuom") or "").strip()
        amount, aunit = number(row.get("amount")), (row.get("amountuom") or "").strip()
        self.audit["fluid:" + category] += 1
        if rate is not None and rate > 0:
            yield fluid_event(stay["stay_key"], start, category, label, rate=rate, unit=unit, row_id=row["orderid"])
        else:
            yield fluid_event(stay["stay_key"], start, category, label, amount=amount, unit=aunit, row_id=row["orderid"])

    # ---- physiology (eight targets) ------------------------------------------------------------
    def iter_physiology(self, stays):
        items = list(CHART_TARGETS) + list(STATIC_ITEMS)
        for row in self._slice("chartevents", stays, key_column="stay_id", item_column="itemid", items=items):
            stay = self._stay_for(row, stays)
            if stay is None:
                continue
            itemid = int(row["itemid"])
            if itemid in STATIC_ITEMS:
                field, factor = STATIC_ITEMS[itemid]
                value = number(row.get("valuenum"))
                if value is not None and value > 0:
                    if field == "weight_kg":
                        value = weight_kg(value)
                    else:
                        value = value * factor
                        value = value if 100 <= value <= 250 else None
                    if value is not None and stay.get(field) is None:
                        stay[field] = value
                continue
            spec = CHART_TARGETS.get(itemid)
            if spec is None:
                continue
            target, source = spec
            t, value = self._minutes(stay, row["charttime"]), number(row.get("valuenum"))
            if t is None or value is None or not 0 <= t < stay["exit_minute"]:
                self.audit["physiology:invalid_time_or_value"] += 1
                continue
            if source == "fahrenheit":
                value, source = (value - 32) * 5 / 9, None
            if not self.within_bounds(target, value):
                continue
            if target == GLUCOSE and not self.config.include_glucose:
                continue
            stored = self._minutes(stay, row.get("storetime"))
            self.audit["physiology:accepted:" + target] += 1
            yield physiology_event(stay["stay_key"], t, target, value, available=max(t, stored) if stored is not None else t, source=source,
                                   row_id=f"{row['stay_id']}:{row['itemid']}:{row['charttime']}", sparse=target == GLUCOSE)

    # ---- laboratory panel -----------------------------------------------------------------------
    def iter_context(self, stays):
        items = sorted(self.labs.by_mimic_itemid)
        for row in self._slice("labevents", stays, key_column="hadm_id", item_column="itemid", items=items):
            stay = self._stay_for(row, stays)
            if stay is None:
                continue
            analyte = self.labs.mimic(row["itemid"])
            t, value = self._minutes(stay, row["charttime"]), number(row.get("valuenum"))
            if analyte is None or t is None or value is None or not 0 <= t < stay["exit_minute"]:
                self.audit["lab:invalid"] += 1
                continue
            stored = self._minutes(stay, row.get("storetime"))
            self.audit["lab:accepted:" + analyte] += 1
            yield lab_event(stay["stay_key"], t, analyte, value, (row.get("valueuom") or "").strip() or self.labs.unit(analyte),
                            available=max(t, stored) if stored is not None else t, row_id=row.get("labevent_id") or f"{row['hadm_id']}:{row['itemid']}:{row['charttime']}")

    # ---- ventilation ------------------------------------------------------------------------------
    def iter_ventilation(self, stays):
        if not self.config.include_ventilation:
            return
        for row in self._slice("procedureevents", stays, key_column="stay_id", item_column="itemid", items=list(VENT_ITEMS)):
            stay = self._stay_for(row, stays)
            mode = VENT_ITEMS.get(int(row["itemid"]))
            if stay is None or mode is None:
                continue
            start, end = self._minutes(stay, row["starttime"]), self._minutes(stay, row["endtime"])
            if start is None:
                continue
            end = end if end is not None and end > start else stay["exit_minute"]
            if end <= 0 or start >= stay["exit_minute"]:
                continue
            self.audit["ventilation:span"] += 1
            yield ventilation_event(stay["stay_key"], max(0.0, start), min(end, stay["exit_minute"]), mode=mode, row_id=row.get("orderid") or row["starttime"])


__all__ = ["MimicTimelineAdapter"]
