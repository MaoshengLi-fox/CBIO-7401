"""SICdb 1.0.8 → unified stay timelines.

``medication`` rows are true rate intervals (a rate change ends the row and opens a new
one), so each continuous row is one ``DrugRecord`` and the shared state machine does the
rest; ``IsSingleDose`` rows are boluses.  ``ReferenceName == 'Fluid'`` rows become fluid
context (sub-categorised; drinking / diet excluded), ``Food`` rows are dropped.
``GivenState`` is not used for decisions (it encodes the reason a segment ended and agrees with the
interval logic).

Physiology is monitor minute data (``data_float_h``): one real minute value per grid step
(history 60 min to match MIMIC charting density, gold 15 min) with blood pressure sources
kept apart; blood glucose comes from ``laboratory`` (BGA 656 first, ZL 348) as a sparse
target; the lab panel is mapped through LOINC codes / names; ventilation spans are derived
from hours with ventilator signal data.  The ICU unit and an exit cross-check come from
``unitlog``; the case endpoint is case close, DEATH when ``OffsetOfDeath`` lies within 2 h.
"""

from __future__ import annotations

from collections import defaultdict
import math
import struct

from ..common.adapter_base import TimelineAdapter, header_of, height_cm, weight_kg
from ..common.contract import GLUCOSE
from ..common.timeline import DrugRecord, fluid_event, lab_event, physiology_event, ventilation_event
from ..common.util import file_sha256, number

REQUIRED = {
    "cases": {"CaseID", "PatientID", "ICUOffset", "TimeOfStay", "AgeOnAdmission", "Sex", "AdmissionUrgency",
              "WeightOnAdmission", "HeightOnAdmission", "OffsetOfDeath", "DischargeState"},
    "d_references": {"ReferenceGlobalID", "ReferenceName", "ReferenceValue", "ReferenceUnit"},
    "medication": {"id", "CaseID", "PatientID", "DrugID", "Offset", "OffsetDrugEnd", "IsSingleDose", "Amount", "AmountPerMinute", "GivenState"},
    "data_float_h": {"id", "CaseID", "DataID", "Offset", "Val", "cnt", "rawdata"},
    "laboratory": {"id", "CaseID", "LaboratoryID", "Offset", "LaboratoryValue"},
    "unitlog": {"id", "CaseID", "Offset", "HospitalUnit"},
}
TABLES = ("cases", "d_references", "medication", "data_float_h", "unitlog", "laboratory")
# signal name -> (target, source, priority within target)
SIGNALS = {
    "HeartRateECG": ("heart_rate", None, 0),
    "HeartRateABP": ("heart_rate", None, 1),
    "HeartRateSPO2": ("heart_rate", None, 2),
    "BloodPressureArterialSystolic": ("blood_pressure.systolic", "invasive", 0),
    "BloodPressureArterialDiastolic": ("blood_pressure.diastolic", "invasive", 0),
    "BloodPressureArterialMAP": ("blood_pressure.mean", "invasive", 0),
    "BloodPressureNISystolic": ("blood_pressure.systolic", "noninvasive", 0),
    "BloodPressureNIDiastolic": ("blood_pressure.diastolic", "noninvasive", 0),
    "BloodPressureNIMAP": ("blood_pressure.mean", "noninvasive", 0),
    "Temperature": ("body_temperature", None, 0),
    "SPO2": ("oxygen_saturation", None, 0),
    "RespRate": ("respiratory_rate", None, 0),
    "RespRateEKG": ("respiratory_rate", None, 1),
}
VITAL_TARGETS = {"heart_rate", "blood_pressure.systolic", "blood_pressure.diastolic", "blood_pressure.mean",
                 "oxygen_saturation", "respiratory_rate", "body_temperature"}
ICU_UNITS = {"CWIN", "INBD", "INIC", "INID", "INCV", "CWCV"}
EXIT_CHECK_TOLERANCE_MINUTES = 120.0    # case close vs first non-ICU transfer in unitlog
DEATH_TOLERANCE_MINUTES = 120.0         # OffsetOfDeath vs case close
URGENCY = {"Urgent": "URGENT", "Elective": "ELECTIVE"}
GLUCOSE_PRIORITY = {"656": 0, "348": 1}          # Glukose (BGA) first, Glukose (ZL) second
# Ventilator evidence: measured signals (SignalFloat) and respirator settings (RespiratorSetting). In SICdb 1.0.8 the
# PEEP / FIO2 rows with data are the RespiratorSetting ids (2278 / 2283), not the SignalFloat ones (711 / 727).
VENT_SIGNALS = ("PEEP", "FIO2", "pPeak", "MV (exp)", "TV (insp)", "PressureSupport")
VENT_CATEGORIES = ("SignalFloat", "RespiratorSetting")
UNIT_DIMENSION = {"g": "g", "mg": "mg", "mcg": "mcg", "µg": "mcg", "ie": "units", "iu": "units", "e": "units", "ml": "ml", "mmol": "mmol",
                  "mol": "mol", "meq": "meq"}


def decode_minutes(raw, offset_seconds):
    """``rawdata`` hex blob → [(seconds, value)] for the 60 minutes of one ``data_float_h`` row."""
    if not raw or raw == "0x":
        return []
    if not raw.startswith("0x"):
        raise ValueError("SICDB rawdata must be 0x-prefixed hex")
    data = bytes.fromhex(raw[2:])
    if len(data) != 240:
        raise ValueError("SICDB rawdata must contain exactly 60 little-endian float32 values")
    out = []
    for minute in range(60):
        word = data[4 * minute:4 * minute + 4]
        if word == b"\x00\x00\x00\x00":
            continue
        value = struct.unpack("<f", word)[0]
        if math.isfinite(value):
            out.append((offset_seconds + 60 * minute, value))
    return out


class SicdbTimelineAdapter(TimelineAdapter):
    library = "sicdb"
    tables = TABLES
    required = REQUIRED

    def __init__(self, source_root, identity, config, *, classifier=None):
        super().__init__(source_root, identity, config, classifier=classifier)
        self.paths = {p.name.removesuffix(".csv.gz"): p for p in self.root.glob("*.csv.gz")}
        self.refs, self.drugs = {}, {}

    # ---- tables -------------------------------------------------------------------------------
    def table_path(self, table):
        return self.paths.get(table)

    def preflight(self):
        result = super().preflight()
        if self.config.sicdb_verify_source_checksums:
            sums = {}
            for line in (self.root / "SHA256SUMS.txt").read_text().splitlines():
                if line.strip():
                    digest, name = line.split(maxsplit=1)
                    sums[name.strip()] = digest
            for table in self.tables:
                name = table + ".csv.gz"
                if sums.get(name) != file_sha256(self.paths[table]):
                    raise ValueError(f"SICDB source integrity failure: {name}")
        for row in self.rows("d_references"):
            if row["ReferenceGlobalID"] in self.refs:
                raise ValueError("Duplicate SICDB reference ID")
            self.refs[row["ReferenceGlobalID"]] = row
        return result

    def rows(self, table, stays=None):
        """Rows of ``table`` as dicts; with ``stays`` only rows of selected cases (CaseID filter before dict building)."""
        if stays is None:
            yield from super().rows(table)
            return
        path = self.paths[table]
        header = header_of(path)
        case_index = header.index("CaseID")
        for values in self.read_rows(table, path, dict_rows=False):
            if len(values) != len(header):
                raise ValueError(f"Malformed SICDB CSV: {table}")
            if "sicdb:" + values[case_index] in stays:
                yield dict(zip(header, values))

    def ref(self, key, field="ReferenceValue", default=""):
        return self.refs.get(key, {}).get(field, default) or default

    # ---- stays --------------------------------------------------------------------------------
    def iter_stays(self, max_stays=None):
        eligible = []
        for row in self.rows("cases"):
            age, origin, end = (number(row[x]) for x in ("AgeOnAdmission", "ICUOffset", "TimeOfStay"))
            if age is None or age < max(self.config.min_age, 20) or origin is None or origin < 0 or end is None:
                self.audit["stays:excluded_age_or_window"] += 1
                continue
            exit_minute = (end - origin) / 60
            if exit_minute < self.config.min_icu_minutes or not row["PatientID"]:
                self.audit["stays:excluded_age_or_window"] += 1
                continue
            sex = self.ref(row["Sex"]).casefold()
            death = number(row.get("OffsetOfDeath"))
            died_in_icu = death is not None and death > 0 and abs((death - origin) / 60 - exit_minute) <= DEATH_TOLERANCE_MINUTES
            eligible.append({
                "stay_key": "sicdb:" + row["CaseID"], "patient_key": "sicdb:" + row["PatientID"],
                "admission_key": "sicdb:" + row["CaseID"], "hospital_key": "sicdb:salzburg",
                "exit_minute": exit_minute, "origin_seconds": origin, "exit_type": "DEATH" if died_in_icu else "ICU_TRANSFER",
                "weight_kg": weight_kg(number(row.get("WeightOnAdmission"))), "height_cm": height_cm(number(row.get("HeightOnAdmission"))),
                "site": {},
                "static_context": {"age": min(90, int(age)), "gender": "M" if sex == "male" else "F" if sex == "female" else "UNKNOWN",
                                   "race": "UNKNOWN", "marital_status": "UNKNOWN",
                                   "admission_type": URGENCY.get(self.ref(row["AdmissionUrgency"]), "UNKNOWN"),
                                   "admission_location": "UNKNOWN", "icu_unit": "UNKNOWN"}})
        return self.select_stays(eligible, max_stays)

    def fill_icu_unit(self, stays):
        """unitlog → static icu_unit (first ICU/IMC unit) and an exit cross-check.

        The case endpoint used as ICU_EXIT is ``TimeOfStay − ICUOffset`` (case close).  The
        first transfer to a non-ICU unit after the last ICU segment is independent evidence
        of ICU exit; ``exit_check`` per stay and the concordance counts in the audit report
        how often the two agree within ``EXIT_CHECK_TOLERANCE_MINUTES``.  The endpoint itself
        is not changed (contract: case close, documented in the lock).
        """
        first, transfers = {}, defaultdict(list)
        for row in self.rows("unitlog", stays):
            unit = self.ref(row["HospitalUnit"])
            t = number(row["Offset"])
            if t is None:
                continue
            key = "sicdb:" + row["CaseID"]
            if unit in ICU_UNITS and (key not in first or t < first[key][0]):
                first[key] = (t, unit)
            transfers[key].append((t, unit))
        for key, (_, unit) in first.items():
            stays[key]["static_context"]["icu_unit"] = unit
        self.audit["stays:icu_unit_from_unitlog"] = len(first)
        for key, stay in stays.items():
            check = {"status": "no_unitlog_icu_entry", "unitlog_exit_minute": None, "delta_minutes": None}
            if key in first:
                log = sorted(transfers[key])
                last_icu = max(i for i, (_, u) in enumerate(log) if u in ICU_UNITS)
                after = log[last_icu + 1:]   # first transfer after the *last* ICU segment (OR / diagnostic trips return to the ICU)
                if not after:
                    check["status"] = "no_transfer_after_last_icu_segment"
                elif not after[0][1]:
                    check["status"] = "unresolved_unit_code"
                else:
                    exit_minute = (after[0][0] - stay["origin_seconds"]) / 60
                    delta = exit_minute - stay["exit_minute"]
                    check = {"status": "concordant" if abs(delta) <= EXIT_CHECK_TOLERANCE_MINUTES else "discordant",
                             "unitlog_exit_minute": round(exit_minute, 2), "delta_minutes": round(delta, 2),
                             "first_non_icu_unit": after[0][1]}
            stay["exit_check"] = check
            self.audit["exit_check:" + check["status"]] += 1

    # ---- medication ---------------------------------------------------------------------------
    def drug(self, key):
        if key not in self.drugs:
            ref = self.refs.get(key, {})
            name, category, unit = (ref.get(x, "") for x in ("ReferenceValue", "ReferenceName", "ReferenceUnit"))
            concept = preferred = None
            status = "non_drug_category"
            if category == "Drug":
                concept, preferred, status = self.identity.resolve(name)
            self.drugs[key] = {"raw_name": name, "category": category, "unit": (unit or "").strip(), "concept_id": concept,
                               "name": preferred, "status": status}
        return self.drugs[key]

    def iter_medication_events(self, stays):
        records = defaultdict(list)
        lower = -float(self.config.pre_admission_history_minutes)
        for row in self.rows("medication", stays):
            stay = stays["sicdb:" + row["CaseID"]]
            drug = self.drug(row["DrugID"])
            self.audit["medication:category:" + (drug["category"] or "?")] += 1
            start, end = number(row["Offset"]), number(row["OffsetDrugEnd"])
            if start is None:
                self.audit["medication:invalid_interval"] += 1
                continue
            start_min = (start - stay["origin_seconds"]) / 60
            end_min = None if end is None else (end - stay["origin_seconds"]) / 60
            if drug["category"] == "Fluid":
                if self.config.include_fluids:
                    yield from self._fluid(stay, row, drug, start_min)
                continue
            if drug["concept_id"] is None:
                self.audit["medication:skipped:" + drug["status"]] += 1
                continue
            if start_min >= stay["exit_minute"] or (end_min if end_min is not None else start_min) < lower:
                self.audit["medication:outside_window"] += 1
                continue
            unit_raw = drug["unit"]
            if row["IsSingleDose"] == "1":
                amount = number(row["Amount"])
                if amount is None or amount <= 0 or not lower <= start_min < stay["exit_minute"]:
                    self.audit["medication:bolus_skipped"] += 1
                    continue
                # SICdb does not record the route of a single dose (IV push, oral, patch …): route "other"
                records[(stay["stay_key"], row["DrugID"])].append(DrugRecord(start=start_min, end=None, rate=None, single_dose=True,
                                                                             row_id=row["id"], amount=amount, amount_unit=unit_raw, route="other"))
                continue
            rate = number(row["AmountPerMinute"])
            if rate is None or rate < 0 or end_min is None or end_min <= start_min:
                self.audit["medication:invalid_rate_or_interval"] += 1
                continue
            dose = self.dose(rate, f"{_dimension(unit_raw)}/min", concept_id=drug["concept_id"], name=drug["name"], weight_kg=stay.get("weight_kg"))
            self.audit["medication:" + ("dose_available" if dose["dose_available"] else "dose_unavailable:" + str(dose["reason"]))] += 1
            records[(stay["stay_key"], row["DrugID"])].append(DrugRecord(start=start_min, end=min(end_min, stay["exit_minute"]),
                                                                         rate=dose["rate_std"] if dose["dose_available"] else rate,
                                                                         single_dose=False, row_id=row["id"], dose=dose))
        # one chain per (stay, concept): several DrugIDs may resolve to the same identity (e.g. Propofol 1% / 2%)
        merged = defaultdict(list)
        for (stay_key, drug_id), recs in records.items():
            drug = self.drug(drug_id)
            merged[(stay_key, drug["concept_id"], drug["name"])].extend(recs)
        for (stay_key, concept, name), recs in merged.items():
            yield from self.emit_drug_events(stay_key, concept, name, recs)

    def _fluid(self, stay, row, drug, start_min):
        category = self.fluids.classify(drug["raw_name"])
        if category is None or not 0 <= start_min < stay["exit_minute"]:
            self.audit["fluid:excluded"] += 1
            return
        rate = number(row.get("AmountPerMinute"))
        amount = number(row.get("Amount"))
        unit = drug["unit"]
        self.audit["fluid:" + category] += 1
        if row["IsSingleDose"] == "1" or rate is None or rate <= 0:
            yield fluid_event(stay["stay_key"], start_min, category, drug["raw_name"], amount=amount, unit=unit, row_id=row["id"])
        else:
            yield fluid_event(stay["stay_key"], start_min, category, drug["raw_name"], rate=round(rate * 60, 3), unit=f"{unit}/hr", row_id=row["id"])

    # ---- physiology ---------------------------------------------------------------------------
    def iter_physiology(self, stays):
        mapping = {key: SIGNALS[ref["ReferenceValue"]] for key, ref in self.refs.items()
                   if ref["ReferenceName"] == "SignalFloat" and ref["ReferenceValue"] in SIGNALS}
        if {m[0] for m in mapping.values()} != VITAL_TARGETS:
            raise ValueError("SICDB reference table does not cover the seven vital-sign targets")
        grid, snap = self.config.sicdb_gold_grid_minutes, self.config.sicdb_physiology_snap_minutes
        history_grid = self.config.sicdb_physiology_grid_minutes
        # per (stay, target, source): grid_minute -> ((distance, priority), t, value, row_id)
        chosen = defaultdict(dict)
        for row in self.rows("data_float_h", stays):
            spec = mapping.get(row["DataID"])
            if spec is None:
                continue
            stay = stays["sicdb:" + row["CaseID"]]
            offset = number(row["Offset"])
            if offset is None:
                continue
            if offset + 3540 < stay["origin_seconds"] or offset >= stay["origin_seconds"] + stay["exit_minute"] * 60:
                continue
            target, source, priority = spec
            try:
                values = decode_minutes(row["rawdata"], offset)
            except ValueError:
                self.audit["physiology:invalid_raw_encoding"] += 1
                continue
            bucket = chosen[(stay["stay_key"], target, source)]
            for seconds, value in values:
                t = (seconds - stay["origin_seconds"]) / 60
                if not 0 <= t < stay["exit_minute"] or not self.within_bounds(target, value):
                    continue
                g = round(t / grid) * grid
                distance = abs(t - g)
                if distance > snap:
                    continue
                key = (distance, priority)
                if g not in bucket or key < bucket[g][0]:
                    bucket[g] = (key, t, value, row["id"])
        for (stay_key, target, source), grid_values in chosen.items():
            for g, (_, t, value, row_id) in grid_values.items():
                visible = g % history_grid == 0
                self.audit["physiology:accepted:" + target] += 1
                self.audit["physiology:history_visible:" + target] += visible
                yield physiology_event(stay_key, t, target, value, source=source, row_id=row_id, in_history=visible)

    # ---- laboratory panel + glucose ------------------------------------------------------------
    def iter_context(self, stays):
        for row in self.rows("laboratory", stays):
            stay = stays["sicdb:" + row["CaseID"]]
            offset, value = number(row["Offset"]), number(row["LaboratoryValue"])
            if offset is None or value is None:
                continue
            t = (offset - stay["origin_seconds"]) / 60
            if not 0 <= t < stay["exit_minute"]:
                continue
            ref = self.refs.get(row["LaboratoryID"])
            if ref is None:
                continue
            if self.config.include_glucose and row["LaboratoryID"] in GLUCOSE_PRIORITY and self.within_bounds(GLUCOSE, value):
                self.audit["physiology:accepted:" + GLUCOSE] += 1
                yield physiology_event(stay["stay_key"], t, GLUCOSE, value, row_id=row["id"], sparse=True)
            analyte = self.labs.sicdb(ref.get("LOINC_code"), ref.get("ReferenceValue"))
            if analyte is None:
                self.audit["lab:outside_panel"] += 1
                continue
            name = ref["ReferenceValue"]
            source = "BGA" if "(BGA)" in name else "ZL" if "(ZL)" in name else None
            unit = ref.get("ReferenceUnit") or ""
            unit = "" if unit == "None" else unit
            self.audit["lab:accepted:" + analyte] += 1
            yield lab_event(stay["stay_key"], t, analyte, value, unit or self.labs.unit(analyte), row_id=row["id"], display=name, source=source)

    # ---- ventilation --------------------------------------------------------------------------
    def iter_ventilation(self, stays):
        if not self.config.include_ventilation:
            return
        ids = {k for k, ref in self.refs.items() if ref["ReferenceName"] in VENT_CATEGORIES and ref["ReferenceValue"] in VENT_SIGNALS}
        hours = defaultdict(set)
        for row in self.rows("data_float_h", stays):
            if row["DataID"] not in ids or row.get("rawdata", "0x") in ("", "0x"):
                continue
            stay = stays["sicdb:" + row["CaseID"]]
            offset = number(row["Offset"])
            if offset is None:
                continue
            h = int((offset - stay["origin_seconds"]) // 3600)
            if 0 <= h * 60 < stay["exit_minute"]:
                hours[stay["stay_key"]].add(h)
        for stay_key, hs in hours.items():
            exit_minute = stays[stay_key]["exit_minute"]
            for start_h, end_h in _runs(sorted(hs)):
                self.audit["ventilation:span"] += 1
                yield ventilation_event(stay_key, start_h * 60, min((end_h + 1) * 60, exit_minute), row_id=f"vent:{stay_key}:{start_h}")


def _dimension(unit):
    return UNIT_DIMENSION.get((unit or "").strip().casefold(), (unit or "").strip().casefold() or "unknown")


def _runs(sorted_hours):
    if not sorted_hours:
        return []
    runs, start, prev = [], sorted_hours[0], sorted_hours[0]
    for h in sorted_hours[1:]:
        if h != prev + 1:
            runs.append((start, prev))
            start = h
        prev = h
    runs.append((start, prev))
    return runs


__all__ = ["REQUIRED", "SIGNALS", "SicdbTimelineAdapter", "decode_minutes"]
