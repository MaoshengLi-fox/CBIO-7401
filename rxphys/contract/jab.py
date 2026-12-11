"""JAB-CTF contract: an ICU world-model benchmark on time origins (``docs/TASK_DEFINITION.md``).

One source for the builder (``data_process``) and every consumer (evaluators, models, prompts):

* **Origins.**  A sample starts at an origin t inside the ICU stay: ``time`` origins are drawn uniformly over the stay,
  ``post_decision`` origins sit at the cutoff of a regimen-difference decision.  Both depend on the past only.
* **Tasks.**  T1 = the next clinician decision (8-way timing + drug × action members); T2 = the physiology over
  (t, t + 6 h] given the realised decisions, revealed step by step; T3 = both, rolled out by the model itself.  One
  label file carries the next decision, every decision within the horizon, the co-interventions and every measurement
  of the eight targets.
* **Visibility by measurement time.**  The history is filtered on when a value was measured; the charting-time rendering
  ships as ``input.available_time.jsonl`` for the evaluation splits.
* **Ten forecast knots** {0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6} h.

The medication-row vocabulary of the model-visible input (``action_type`` start / stop / rate_change / bolus with rate
fields) and the decision definition (regimen difference over a 10-minute window) are part of this contract.
"""

from __future__ import annotations

import math
from typing import Any

from rxphys.contract.drug_classes import DRUG_CLASSES

CONTRACT_VERSION = "jab_ctf_v7_worldmodel"
PROFILE = "jab_ctf_v7_worldmodel_1.0"
INPUT_SCHEMA = "rxtraj_jabctf_input_7.0"
LABEL_SCHEMA = "rxphy_jab_v7_labels_1.0"
DATASET_SCHEMA = "rxphy_jab_v7_dataset_1.0"
TAG_SCHEMA = "jab_v7_task_tags_1.0"
EVENT_SCOPE = "infusion_core_v6"          # the medication event scope (continuous infusions + boluses), unchanged since v6

# ---- physiology targets ---------------------------------------------------------------------------------------------
GLUCOSE = "blood_glucose"
TARGET_ORDER: tuple[str, ...] = ("heart_rate", "blood_pressure.systolic", "blood_pressure.diastolic", "blood_pressure.mean",
                                 "oxygen_saturation", "respiratory_rate", "body_temperature", GLUCOSE)
TARGET_UNITS: dict[str, str] = {"heart_rate": "bpm", "blood_pressure.systolic": "mmHg", "blood_pressure.diastolic": "mmHg",
                                "blood_pressure.mean": "mmHg", "oxygen_saturation": "%", "respiratory_rate": "breaths/min",
                                "body_temperature": "°C", GLUCOSE: "mg/dL"}
SPARSE_TARGETS: tuple[str, ...] = (GLUCOSE,)
BLOOD_PRESSURE_TARGETS: tuple[str, ...] = ("blood_pressure.systolic", "blood_pressure.diastolic", "blood_pressure.mean")
BLOOD_PRESSURE_SOURCES: tuple[str, ...] = ("invasive", "noninvasive")

# ---- time ------------------------------------------------------------------------------------------------------------
HISTORY_WINDOW_HOURS = 24.0
PREDICTION_GRID_HOURS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
HORIZON_HOURS = PREDICTION_GRID_HOURS[-1]
# T1 next-decision timing: six bins (minutes after the origin) + two terminal states.
DECISION_TIME_BINS_MINUTES: tuple[tuple[float, float], ...] = ((0, 15), (15, 30), (30, 60), (60, 120), (120, 240), (240, 360))
NEXT_DECISION_STATUS: tuple[str, ...] = ("DECISION", "NONE_WITHIN_HORIZON", "ICU_EXIT_FIRST")
TERMINAL_TYPES: tuple[str, ...] = ("ICU_TRANSFER", "DEATH", "NONE")
ORIGIN_TYPES: tuple[str, ...] = ("time", "post_decision")
VISIBILITY_MODES: tuple[str, ...] = ("measured", "available")

# ---- medication vocabulary -------------------------------------------------------------------------------------------
# Timeline events (builder side).  A restart is an INFUSION_START with ``minutes_since_previous_episode``.
EVENT_TYPES: tuple[str, ...] = ("INFUSION_START", "TITRATE", "STOP", "BOLUS")
CHANGE_EVENT_TYPES: tuple[str, ...] = ("INFUSION_START", "STOP", "TITRATE")
TITRATE_DIRECTIONS: tuple[str, ...] = ("UP", "DOWN")
ROUTES: tuple[str, ...] = ("IV_continuous", "IV_push", "SC", "PO", "transdermal", "other")
EVENT_TYPE_TO_ACTION_TYPE = {"INFUSION_START": "start", "STOP": "stop", "TITRATE": "rate_change", "BOLUS": "bolus"}
# Model-visible medication rows.
ACTION_TYPES: tuple[str, ...] = ("start", "stop", "rate_change", "bolus")
MEDICATION_ROW_FIELDS: tuple[str, ...] = ("action_type", "administration_type", "item", "route")
DOSE_FIELDS: tuple[str, ...] = ("rate_before", "rate_after", "rate_std_unit", "rate_before_raw", "rate_after_raw", "rate_unit_raw",
                                "dose_available", "norepinephrine_equivalent", "direction", "drug_class", "minutes_from_cutoff",
                                "minutes_since_previous_episode")
# Decision members (labels and predictions): start / stop / up / down; "adjust" = a rate change whose direction cannot be
# read (incomparable units), labels only.
DECISION_ACTIONS: tuple[str, ...] = ("start", "stop", "up", "down")
LABEL_MEMBER_ACTIONS: tuple[str, ...] = DECISION_ACTIONS + ("adjust",)

_SOURCE_FIELDS = {"sample_id", "input"}
_INPUT_FIELDS = {"static_context", "history_window_hours", "hours_since_icu_admission", "history_events", "current_physiology",
                 "active_medications", "last_decision", "prediction_knots_hours"}
_LAST_DECISION_FIELDS = {"minutes_before_origin", "medication_administrations"}
_CURRENT_PHYSIOLOGY_FIELDS = {"target_id", "value", "unit", "recency_hours", "source"}
_PRIVATE_KEYS = {"subject_id", "hadm_id", "stay_id", "episode_index", "item_index", "elapsed_hours", "label", "origin_type",
                 "next_decision", "future_decisions", "future_co_interventions", "future_measurements", "terminal", "task_tags"}
_LABEL_FIELDS = {"schema_version", "origin_type", "horizon_end_hours", "terminal", "next_decision", "future_decisions",
                 "future_co_interventions", "future_measurements"}
_MEMBER_FIELDS = {"concept_id", "drug_class", "action", "dose_available", "rate_before", "rate_after", "rate_std_unit", "dose_bin"}


def decision_time_bin(minutes: float) -> int:
    """Index of the T1 timing bin of a decision ``minutes`` after the origin (0 < minutes ≤ 360)."""
    for k, (lo, hi) in enumerate(DECISION_TIME_BINS_MINUTES):
        if lo < minutes <= hi + 1e-8:
            return k
    raise ValueError(f"decision time outside (0, {DECISION_TIME_BINS_MINUTES[-1][1]}] min: {minutes}")


# ----------------------------------------------------------------------------- input
def validate_input_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate a public input record and return its ``input`` payload."""
    source = _obj(record, "JAB source record")
    _exact(source, _SOURCE_FIELDS, "JAB source record")
    if not isinstance(source.get("sample_id"), str) or not source["sample_id"].strip():
        raise ValueError("sample_id must be a nonempty string")
    payload = _obj(source["input"], "input")
    _exact(payload, _INPUT_FIELDS, "JAB input")
    _reject_private(payload)
    window = _num(payload.get("history_window_hours"), "history_window_hours")
    if not math.isclose(window, HISTORY_WINDOW_HOURS, abs_tol=1e-8):
        raise ValueError(f"history_window_hours must be {HISTORY_WINDOW_HOURS}")
    if _num(payload.get("hours_since_icu_admission"), "hours_since_icu_admission") < 0:
        raise ValueError("hours_since_icu_admission cannot be negative")
    for i, raw in enumerate(_lst(payload.get("history_events"), "history_events")):
        event = _obj(raw, f"history_events[{i}]")
        t = _num(event.get("hours_from_cutoff"), f"history_events[{i}].hours_from_cutoff")
        if t < -window - 1e-8 or t > 1e-8:
            raise ValueError(f"history_events[{i}] time {t} outside [-{window}, 0]")
        for row in event.get("medication_administrations") or []:
            _validate_medication_row(row, f"history_events[{i}]")
    last = payload.get("last_decision")
    if last is not None:
        last = _obj(last, "last_decision")
        _exact(last, _LAST_DECISION_FIELDS, "last_decision")
        if _num(last.get("minutes_before_origin"), "last_decision.minutes_before_origin") < -1e-8:
            raise ValueError("last_decision.minutes_before_origin cannot be negative")
        rows = _lst(last.get("medication_administrations"), "last_decision.medication_administrations")
        if not rows:
            raise ValueError("last_decision must list at least one row")
        for row in rows:
            _validate_medication_row(row, "last_decision")
    _lst(payload.get("active_medications"), "active_medications")
    knots = tuple(_num(k, "prediction_knots_hours") for k in _lst(payload.get("prediction_knots_hours"), "prediction_knots_hours"))
    if knots != PREDICTION_GRID_HOURS:
        raise ValueError(f"Expected prediction knots {PREDICTION_GRID_HOURS}, got {knots}")
    _validate_current_physiology(payload)
    return payload


def _validate_medication_row(row: Any, where: str) -> None:
    row = _obj(row, f"{where}.medication_administrations[]")
    allowed = set(MEDICATION_ROW_FIELDS) | set(DOSE_FIELDS)
    extra = set(row) - allowed
    missing = set(MEDICATION_ROW_FIELDS) - set(row)
    if extra or missing:
        raise ValueError(f"{where} medication row fields invalid; missing={sorted(missing)} extra={sorted(extra)}")
    if row["action_type"] not in ACTION_TYPES:
        raise ValueError(f"{where} unsupported action_type {row['action_type']!r}")
    if "dose_available" in row and not isinstance(row["dose_available"], bool):
        raise ValueError(f"{where} dose_available must be boolean")
    for key in ("rate_before", "rate_after", "rate_before_raw", "rate_after_raw", "norepinephrine_equivalent", "minutes_since_previous_episode"):
        if row.get(key) is not None:
            _num(row[key], f"{where}.{key}")
    if row["action_type"] == "rate_change" and row.get("dose_available") and (row.get("rate_before") is None or row.get("rate_after") is None):
        raise ValueError(f"{where} rate_change with dose must carry rate_before and rate_after")
    if row.get("direction") not in (None, *TITRATE_DIRECTIONS):
        raise ValueError(f"{where} invalid titration direction")
    if row.get("minutes_from_cutoff") is not None and _num(row["minutes_from_cutoff"], f"{where}.minutes_from_cutoff") > 1e-8:
        raise ValueError(f"{where} minutes_from_cutoff must be <= 0 (decision rows precede or equal the cutoff)")


def _validate_current_physiology(payload: dict[str, Any]) -> None:
    seen: set[str] = set()
    for i, raw in enumerate(_lst(payload.get("current_physiology"), "current_physiology")):
        row = _obj(raw, f"current_physiology[{i}]")
        _exact(row, _CURRENT_PHYSIOLOGY_FIELDS, f"current_physiology[{i}]")
        target = row.get("target_id")
        if target not in TARGET_UNITS or target in seen:
            raise ValueError(f"current_physiology target invalid or duplicated: {target!r}")
        if str(row.get("unit")).strip().casefold() != TARGET_UNITS[target].casefold():
            raise ValueError(f"unit for {target} must be {TARGET_UNITS[target]!r}")
        value, recency, source = row.get("value"), row.get("recency_hours"), row.get("source")
        if (value is None) != (recency is None):
            raise ValueError(f"{target} value and recency_hours must both be null or numeric")
        if value is not None:
            _num(value, f"{target}.value")
            if _num(recency, f"{target}.recency_hours") < 0:
                raise ValueError(f"{target}.recency_hours cannot be negative")
        if target in BLOOD_PRESSURE_TARGETS:
            if source not in (None, *BLOOD_PRESSURE_SOURCES):
                raise ValueError(f"{target}.source must be invasive/noninvasive/null")
        elif source is not None:
            raise ValueError(f"{target}.source must be null")
        seen.add(target)
    if seen != set(TARGET_ORDER):
        raise ValueError(f"Expected exactly {len(TARGET_ORDER)} physiology targets; missing={sorted(set(TARGET_ORDER) - seen)}")


# ----------------------------------------------------------------------------- labels
def validate_label(record: dict[str, Any]) -> dict[str, Any]:
    """Validate one private label record and return ``label``."""
    rec = _obj(record, "label record")
    for key in ("sample_id", "label", "task_tags"):
        if key not in rec:
            raise ValueError(f"label record missing {key}")
    label = _obj(rec["label"], "label")
    _exact(label, _LABEL_FIELDS, "label")
    if label["schema_version"] != LABEL_SCHEMA:
        raise ValueError(f"label schema must be {LABEL_SCHEMA}")
    if label["origin_type"] not in ORIGIN_TYPES:
        raise ValueError(f"origin_type must be one of {ORIGIN_TYPES}")
    end = _num(label["horizon_end_hours"], "horizon_end_hours")
    if not 0 < end <= HORIZON_HOURS + 1e-8:
        raise ValueError(f"horizon_end_hours outside (0, {HORIZON_HOURS}]")
    terminal = _obj(label["terminal"], "terminal")
    _exact(terminal, {"event_type", "time_hours"}, "terminal")
    if terminal["event_type"] not in TERMINAL_TYPES:
        raise ValueError("terminal.event_type invalid")
    if (terminal["event_type"] == "NONE") != (terminal["time_hours"] is None):
        raise ValueError("terminal.time_hours must be null exactly when event_type is NONE")
    if terminal["time_hours"] is not None and not math.isclose(_num(terminal["time_hours"], "terminal.time_hours"), end, abs_tol=1e-6):
        raise ValueError("an ICU exit within the horizon ends the horizon")
    decisions = _lst(label["future_decisions"], "future_decisions")
    last_t = 0.0
    for i, d in enumerate(decisions):
        d = _obj(d, f"future_decisions[{i}]")
        _exact(d, {"time_hours", "members"}, f"future_decisions[{i}]")
        t = _num(d["time_hours"], f"future_decisions[{i}].time_hours")
        if not 0 < t <= end + 1e-8 or t < last_t - 1e-9:
            raise ValueError(f"future_decisions[{i}] time {t} out of order or outside (0, {end}]")
        last_t = t
        _validate_members(d["members"], f"future_decisions[{i}]")
    nd = _obj(label["next_decision"], "next_decision")
    _exact(nd, {"status", "time_hours", "time_bin", "members"}, "next_decision")
    if nd["status"] not in NEXT_DECISION_STATUS:
        raise ValueError("next_decision.status invalid")
    if nd["status"] == "DECISION":
        if not decisions:
            raise ValueError("next_decision is DECISION but future_decisions is empty")
        first = decisions[0]
        if not math.isclose(_num(nd["time_hours"], "next_decision.time_hours"), first["time_hours"], abs_tol=1e-6) or nd["members"] != first["members"]:
            raise ValueError("next_decision must equal future_decisions[0]")
        if nd["time_bin"] != decision_time_bin(first["time_hours"] * 60):
            raise ValueError("next_decision.time_bin does not match its time")
    else:
        if decisions or nd["time_hours"] is not None or nd["time_bin"] is not None or nd["members"]:
            raise ValueError(f"next_decision {nd['status']} must carry no time / bin / members and no future decisions")
        if nd["status"] == "ICU_EXIT_FIRST" and terminal["event_type"] == "NONE":
            raise ValueError("ICU_EXIT_FIRST needs an ICU exit within the horizon")
        if nd["status"] == "NONE_WITHIN_HORIZON" and terminal["event_type"] != "NONE":
            raise ValueError("NONE_WITHIN_HORIZON is only for horizons without an ICU exit")
    co = _obj(label["future_co_interventions"], "future_co_interventions")
    _exact(co, {"boluses", "fluids"}, "future_co_interventions")
    for key in ("boluses", "fluids"):
        for i, row in enumerate(_lst(co[key], f"future_co_interventions.{key}")):
            t = _num(_obj(row, key).get("time_hours"), f"{key}[{i}].time_hours")
            if not 0 < t <= end + 1e-8:
                raise ValueError(f"future_co_interventions.{key}[{i}] outside the horizon")
    _validate_measurements(label["future_measurements"], end)
    return label


def _validate_members(rows: Any, where: str) -> None:
    rows = _lst(rows, f"{where}.members")
    if not rows:
        raise ValueError(f"{where} decision without members")
    for m in rows:
        m = _obj(m, f"{where}.member")
        _exact(m, _MEMBER_FIELDS, f"{where}.member")
        if m["action"] not in LABEL_MEMBER_ACTIONS:
            raise ValueError(f"{where} member action {m['action']!r} invalid")
        if m["drug_class"] not in DRUG_CLASSES:
            raise ValueError(f"{where} member drug_class {m['drug_class']!r} invalid")
        if not isinstance(m["dose_available"], bool):
            raise ValueError(f"{where} member dose_available must be boolean")


def _validate_measurements(rows: Any, end: float) -> None:
    rows = _lst(rows, "future_measurements")
    if [_obj(r, "future_measurements").get("target_id") for r in rows] != list(TARGET_ORDER):
        raise ValueError(f"future_measurements must list the {len(TARGET_ORDER)} targets in contract order")
    for r in rows:
        if r.get("unit") != TARGET_UNITS[r["target_id"]]:
            raise ValueError(f"future_measurements unit mismatch for {r['target_id']}")
        for o in _lst(r.get("observations"), "observations"):
            o = _obj(o, "observation")
            lead = _num(o.get("lead_time_hours"), "lead_time_hours")
            _num(o.get("value"), "value")
            if not 0 < lead <= end + 1e-8:
                raise ValueError(f"observation at {lead} h outside (0, {end}]")
            if r["target_id"] in BLOOD_PRESSURE_TARGETS and o.get("source") not in BLOOD_PRESSURE_SOURCES:
                raise ValueError("blood pressure observations must carry a source")


# ----------------------------------------------------------------------------- helpers
def _reject_private(value: Any, path: str = "input") -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if str(k).casefold() in _PRIVATE_KEYS:
                raise ValueError(f"Evaluator-private field is forbidden at {path}.{k}")
            _reject_private(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _reject_private(v, f"{path}[{i}]")


def _obj(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _lst(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list")
    return value


def _exact(value: dict[str, Any], expected: set[str], name: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{name} fields do not match contract; missing={sorted(expected - set(value))}, extra={sorted(set(value) - expected)}")


def _num(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


__all__ = ["ACTION_TYPES", "BLOOD_PRESSURE_SOURCES", "BLOOD_PRESSURE_TARGETS", "CHANGE_EVENT_TYPES", "CONTRACT_VERSION", "DATASET_SCHEMA",
           "DECISION_ACTIONS", "DECISION_TIME_BINS_MINUTES", "DOSE_FIELDS", "DRUG_CLASSES", "EVENT_SCOPE", "EVENT_TYPES",
           "EVENT_TYPE_TO_ACTION_TYPE", "GLUCOSE", "HISTORY_WINDOW_HOURS", "HORIZON_HOURS", "INPUT_SCHEMA", "LABEL_MEMBER_ACTIONS",
           "LABEL_SCHEMA", "MEDICATION_ROW_FIELDS", "NEXT_DECISION_STATUS", "ORIGIN_TYPES", "PREDICTION_GRID_HOURS", "PROFILE", "ROUTES",
           "SPARSE_TARGETS", "TAG_SCHEMA", "TARGET_ORDER", "TARGET_UNITS", "TERMINAL_TYPES", "TITRATE_DIRECTIONS", "VISIBILITY_MODES",
           "decision_time_bin", "validate_input_record", "validate_label"]
