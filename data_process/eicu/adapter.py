"""eICU-CRD 2.0 → unified stay timelines.

Medication truth is the nurse-charted pump snapshot (``infusionDrug``).  Each snapshot is
normalised to a rate with a dose dict (``common.dose``), snapshots of one (stay, drug)
become zero-order-hold intervals (``timeline.snapshots_to_intervals``) and the shared
state machine emits INFUSION_START / TITRATE / STOP / INTERRUPTION — so the 60-minute
rule is the same code as in MIMIC and SICdb.  Rows whose unit cannot be converted
(ml/hr, unit-less) are still evidence that the pump runs (``dose_available = False``)
and never yield titrations.  Rows the resolver marks as non-medication (fluids) become
fluid context.

Physiology is ``nurseCharting`` (availability = entry offset), the lab panel and the
sparse glucose target come from ``lab``, ventilation spans from ``respiratoryCare``.
Per-hospital dose availability (share of infusion rows with a convertible dose) becomes
the ``hospital_unit_quality`` site tag (the share is bimodal across hospitals).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re

from ..common.adapter_base import TimelineAdapter, height_cm, weight_kg
from ..common.contract import GLUCOSE
from ..common.timeline import fluid_event, lab_event, physiology_event, snapshots_to_intervals, ventilation_event
from ..common.util import number

REQUIRED = {
    "patient": {"patientunitstayid", "uniquepid", "patienthealthsystemstayid", "unitdischargeoffset", "age", "hospitalid",
                "admissionweight", "admissionheight"},
    "infusionDrug": {"patientunitstayid", "infusiondrugid", "infusionoffset", "drugname", "drugrate", "infusionrate", "patientweight"},
    "nurseCharting": {"patientunitstayid", "nursingchartid", "nursingchartoffset", "nursingchartentryoffset",
                      "nursingchartcelltypevallabel", "nursingchartcelltypevalname", "nursingchartvalue"},
    "lab": {"patientunitstayid", "labid", "labresultoffset", "labresultrevisedoffset", "labname", "labresult"},
    "respiratoryCare": {"patientunitstayid", "respcareid", "ventstartoffset", "ventendoffset", "priorventstartoffset", "priorventendoffset"},
    "hospital": {"hospitalid", "numbedscategory", "teachingstatus", "region"},
}
OPTIONAL_TABLES = ("respiratoryCare", "hospital")
# (vallabel, valname) casefolded -> (target, source, fahrenheit)
NURSE_NAMES = {
    ("heart rate", "heart rate"): ("heart_rate", None, False),
    ("o2 saturation", "o2 saturation"): ("oxygen_saturation", None, False),
    ("respiratory rate", "respiratory rate"): ("respiratory_rate", None, False),
    ("temperature", "temperature (c)"): ("body_temperature", None, False),
    ("temperature", "temperature (f)"): ("body_temperature", None, True),
    ("invasive bp", "invasive bp systolic"): ("blood_pressure.systolic", "invasive", False),
    ("invasive bp", "invasive bp diastolic"): ("blood_pressure.diastolic", "invasive", False),
    ("invasive bp", "invasive bp mean"): ("blood_pressure.mean", "invasive", False),
    ("arterial line map (mmhg)", "value"): ("blood_pressure.mean", "invasive", False),
    ("map (mmhg)", "value"): ("blood_pressure.mean", "noninvasive", False),
    ("non-invasive bp", "non-invasive bp systolic"): ("blood_pressure.systolic", "noninvasive", False),
    ("non-invasive bp", "non-invasive bp diastolic"): ("blood_pressure.diastolic", "noninvasive", False),
    ("non-invasive bp", "non-invasive bp mean"): ("blood_pressure.mean", "noninvasive", False),
}
RACE = {"caucasian": "WHITE", "african american": "BLACK/AFRICAN AMERICAN", "hispanic": "HISPANIC/LATINO",
        "asian": "ASIAN", "native american": "AMERICAN INDIAN/ALASKA NATIVE"}
UNIT_SUFFIX = re.compile(r"\(([^()]*)\)\s*$")
GLUCOSE_LABNAMES = ("bedside glucose", "glucose")


def upper(value, default="UNKNOWN"):
    text = str(value or "").strip()
    return text.upper() if text else default


class EicuTimelineAdapter(TimelineAdapter):
    library = "eicu"
    required = REQUIRED

    def __init__(self, source_root, identity, config, *, classifier=None):
        super().__init__(source_root, identity, config, classifier=classifier)
        self.paths = {}
        for p in self.root.iterdir():
            if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")):
                self.paths[p.name.removesuffix(".gz").removesuffix(".csv").casefold()] = p
        self.hospital_rows = defaultdict(Counter)

    # ---- tables -------------------------------------------------------------------------------
    @property
    def tables(self):
        t = ["patient", "infusionDrug", "nurseCharting", "lab"]
        if self.config.include_ventilation and "respiratorycare" in self.paths:
            t.append("respiratoryCare")
        if "hospital" in self.paths:
            t.append("hospital")
        return t

    def table_path(self, table):
        return self.paths.get(table.casefold())

    def _selected(self, table, stays):
        for row in self.rows(table):
            stay = stays.get("eicu:" + row["patientunitstayid"])
            if stay is not None:
                yield row, stay

    # ---- stays --------------------------------------------------------------------------------
    def iter_stays(self, max_stays=None):
        eligible = []
        for row in self.rows("patient"):
            age_text = row["age"].strip()
            age = 90.0 if age_text in (">89", "> 89") else number(age_text)
            end = number(row["unitdischargeoffset"])
            if age is None or age < self.config.min_age or end is None or end < self.config.min_icu_minutes or not row["uniquepid"].strip():
                self.audit["stays:excluded_age_or_window"] += 1
                continue
            gender = row.get("gender", "").strip().casefold()
            eligible.append({
                "stay_key": "eicu:" + row["patientunitstayid"], "patient_key": "eicu:" + row["uniquepid"].strip(),
                "admission_key": "eicu:" + row["patienthealthsystemstayid"], "hospital_key": "eicu:" + row["hospitalid"],
                "exit_minute": end, "exit_type": "ICU_TRANSFER",
                "weight_kg": weight_kg(number(row.get("admissionweight"))), "height_cm": height_cm(number(row.get("admissionheight"))),
                "static_context": {
                    "age": min(90, int(age)), "gender": "M" if gender == "male" else "F" if gender == "female" else "UNKNOWN",
                    "race": RACE.get(row.get("ethnicity", "").strip().casefold(), "UNKNOWN"), "marital_status": "UNKNOWN",
                    "admission_type": upper(row.get("unitstaytype")), "admission_location": upper(row.get("unitadmitsource")),
                    "icu_unit": row.get("unittype", "").strip() or "UNKNOWN"},
            })
        selected = self.select_stays(eligible, max_stays)
        hospitals = self.hospital_metadata()
        for stay in selected:
            stay["site"] = hospitals.get(stay["hospital_key"], {"bed_size": "UNKNOWN", "teaching": "UNKNOWN", "region": "UNKNOWN"})
        return selected

    def hospital_metadata(self):
        """hospital.csv → per-hospital bed-size band / teaching status / region (task tags only)."""
        if "hospital" not in self.tables:
            return {}
        out = {}
        for row in self.rows("hospital"):
            out["eicu:" + row["hospitalid"]] = {"bed_size": upper(row.get("numbedscategory")),
                                                "teaching": upper(row.get("teachingstatus")), "region": upper(row.get("region"))}
        return out

    def annotate_stays(self, stays):
        """hospital_unit_quality = share of dose-available infusion rows in the stay's hospital."""
        threshold = self.config.hospital_unit_quality_threshold
        for stay in stays.values():
            c = self.hospital_rows.get(stay["hospital_key"])
            share = (c["dose_available"] / c["rows"]) if c and c["rows"] else None
            stay["site"] = dict(stay.get("site") or {}, unit_quality=None if share is None else ("high" if share >= threshold else "low"),
                                dose_available_share=None if share is None else round(share, 3))

    # ---- medication ---------------------------------------------------------------------------
    def iter_medication_events(self, stays):
        snapshots = defaultdict(list)
        names = {}
        lower = -float(self.config.pre_admission_history_minutes)
        for row, stay in self._selected("infusionDrug", stays):
            t = number(row["infusionoffset"])
            if t is None or not lower <= t < stay["exit_minute"]:
                self.audit["infusion:outside_window"] += 1
                continue
            concept, name, status = self.identity.resolve(row["drugname"])
            if concept is None:
                if status == "non_medication" and self.config.include_fluids:
                    yield from self._fluid_snapshot(stay, row, t)
                else:
                    self.audit["infusion:" + status] += 1
                continue
            raw_text = str(row.get("drugrate", "")).strip()
            raw = number(raw_text)
            if raw is None and raw_text.casefold() == "off":
                raw = 0.0
            if raw is None or raw < 0:
                self.audit["infusion:unparseable_rate"] += 1
                continue
            unit = self._unit_text(row["drugname"])
            weight = weight_kg(number(row.get("patientweight"))) or stay.get("weight_kg")
            dose = self.dose(raw, unit, concept_id=concept, name=name, weight_kg=weight)
            hosp = self.hospital_rows[stay["hospital_key"]]
            hosp["rows"] += 1
            hosp["dose_available"] += int(dose["dose_available"])
            self.audit["infusion:" + ("dose_available" if dose["dose_available"] else "dose_unavailable:" + str(dose["reason"]))] += 1
            cmp_rate = dose["rate_std"] if dose["dose_available"] else raw
            snapshots[(stay["stay_key"], concept)].append((t, cmp_rate, dose, row["infusiondrugid"]))
            names[concept] = name
        for (stay_key, concept), snaps in snapshots.items():
            stay = stays[stay_key]
            records = snapshots_to_intervals(snaps, end_minute=stay["exit_minute"], default_hold_minutes=self.config.eicu_snapshot_hold_minutes)
            yield from self.emit_drug_events(stay_key, concept, names[concept], records)

    @staticmethod
    def _unit_text(drugname):
        m = UNIT_SUFFIX.search(drugname or "")
        return m.group(1).strip() if m else ""

    def _fluid_snapshot(self, stay, row, t):
        name = UNIT_SUFFIX.sub("", row["drugname"] or "").strip()
        category = self.fluids.classify(name)
        if category is None or t < 0:
            self.audit["fluid:excluded"] += 1
            return
        rate = number(row.get("drugrate")) or number(row.get("infusionrate"))
        self.audit["fluid:" + category] += 1
        yield fluid_event(stay["stay_key"], t, category, name, rate=rate, unit="ml/hr" if rate is not None else "", row_id=row["infusiondrugid"])

    # ---- physiology ---------------------------------------------------------------------------
    def iter_physiology(self, stays):
        for row, stay in self._selected("nurseCharting", stays):
            key = (row["nursingchartcelltypevallabel"].strip().casefold(), row["nursingchartcelltypevalname"].strip().casefold())
            mapping = NURSE_NAMES.get(key)
            if mapping is None:
                continue
            target, source, fahrenheit = mapping
            t, entered, value = number(row["nursingchartoffset"]), number(row["nursingchartentryoffset"]), number(row["nursingchartvalue"])
            if t is None or value is None or not 0 <= t < stay["exit_minute"]:
                self.audit["physiology:invalid_time_or_value"] += 1
                continue
            if fahrenheit:
                value = (value - 32) * 5 / 9
            if not self.within_bounds(target, value):
                continue
            self.audit["physiology:accepted:" + target] += 1
            yield physiology_event(stay["stay_key"], t, target, value, available=max(t, entered) if entered is not None else t,
                                   source=source, row_id=row["nursingchartid"])

    # ---- laboratory panel + glucose target ----------------------------------------------------
    def iter_context(self, stays):
        for row, stay in self._selected("lab", stays):
            t, revised, value = number(row["labresultoffset"]), number(row["labresultrevisedoffset"]), number(row["labresult"])
            if t is None or value is None or not 0 <= t < stay["exit_minute"]:
                self.audit["lab:invalid"] += 1
                continue
            available = max(t, revised) if revised is not None else t
            labname = row["labname"].strip()
            if self.config.include_glucose and labname.casefold() in GLUCOSE_LABNAMES and self.within_bounds(GLUCOSE, value):
                self.audit["physiology:accepted:" + GLUCOSE] += 1
                yield physiology_event(stay["stay_key"], t, GLUCOSE, value, available=available, row_id=row["labid"], sparse=True)
            analyte = self.labs.eicu(labname)
            if analyte is None:
                self.audit["lab:outside_panel"] += 1
                continue
            self.audit["lab:accepted:" + analyte] += 1
            unit = (row.get("labmeasurenamesystem") or "").strip() or self.labs.unit(analyte)
            yield lab_event(stay["stay_key"], t, analyte, value, unit, available=available, row_id=row["labid"], display=labname)

    # ---- ventilation --------------------------------------------------------------------------
    def iter_ventilation(self, stays):
        if not self.config.include_ventilation or "respiratoryCare" not in self.tables:
            return
        spans = defaultdict(list)
        for row, stay in self._selected("respiratoryCare", stays):
            for a, b in (("ventstartoffset", "ventendoffset"), ("priorventstartoffset", "priorventendoffset")):
                start, end = number(row.get(a)), number(row.get(b))
                if start is None or start == 0 and (end is None or end == 0):
                    continue
                end = end if end and end > start else stay["exit_minute"]
                spans[stay["stay_key"]].append((max(0.0, start), min(end, stay["exit_minute"]), row["respcareid"]))
        for stay_key, rows in spans.items():
            for start, end, row_id in _merge_spans(rows):
                self.audit["ventilation:span"] += 1
                yield ventilation_event(stay_key, start, end, row_id=row_id)


def _merge_spans(rows):
    merged = []
    for start, end, rid in sorted(rows):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]), merged[-1][2])
        else:
            merged.append((start, end, rid))
    return merged


__all__ = ["EicuTimelineAdapter", "NURSE_NAMES", "REQUIRED"]
