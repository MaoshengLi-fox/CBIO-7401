"""Cut one stay timeline into origins: model input + one label file for T1 / T2 / T3 (``docs/TASK_DEFINITION.md``).

**Decisions.**  The running-infusion regimen R(t) = {drug → rate}; every change point of R (infusion start / stop / rate
change) is a candidate; change points within a window that opens at the first change and spans at most
``decision_window_minutes`` form one decision; its action is R(after) − R(before), one row per drug (start / stop /
rate_change with rate_before → rate_after).  Boluses, interruptions, fluids, labs and ventilation are visible history only.

**Origins** (both depend on the past only):

* ``time`` — ``origins_time_per_stay`` minutes drawn uniformly in [min_history, exit − min_post_cutoff] with a per-stay
  seeded RNG.  An origin that falls inside an open decision window (a regimen change happened less than
  ``decision_window_minutes`` before it) moves to the window's end, so a decision is never split by the origin; whether
  the window is open is known from the past because windows have a fixed maximum length.
* ``post_decision`` — up to ``origins_decision_per_stay`` decision cutoffs, any non-empty regimen difference (start /
  stop / rate change, with or without dose evidence).

**Input**: 24 h history rendered with measurement-time visibility (``visibility = measured``), current physiology,
running infusions, the last completed decision and the time since ICU admission.  **Label**: the next decision (T1),
every decision in the horizon (T2 conditioning / T3 gold), the co-interventions (boluses, fluids) and every measurement
of the eight targets in (t, t + 6 h] (an ICU exit ends the horizon).
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import random

from .contract import (BLOOD_PRESSURE_TARGETS, CHANGE_EVENT_TYPES, CURRENT_PHYSIOLOGY_MINUTES, DRUG_CLASSES, FLUID_CATEGORY_TEXT, GLUCOSE,
                       HISTORY_MINUTES, HORIZON_MINUTES, INFUSION_ADMINISTRATION_TYPE, INFUSION_ROUTE_TEXT, INTERRUPTION_CATEGORY_TEXT,
                       KIND_FLUID, KIND_INTERRUPTION, KIND_LAB, KIND_MEDICATION, KIND_PHYSIOLOGY, KIND_VENTILATION, LAB_CATEGORY,
                       LABEL_SCHEMA, PHYSIOLOGY_CATEGORY, PREDICTION_GRID_HOURS, TAG_SCHEMA, TARGET_ORDER, TARGET_UNITS,
                       VENTILATION_CATEGORY_TEXT, decision_time_bin)
from .physio import CATALOG, catalog_key
from .tags import DrugClassifier, _bin, _single, map_stratum
from .timeline import render_medication_row
from .util import fmt, json_text


# ----------------------------------------------------------------------------- regimen and decisions
def _state(e):
    """Regimen entry after event ``e`` (None after a STOP)."""
    if e["event_type"] == "STOP":
        return None
    dose = e.get("dose") or {}
    return {"rate": e.get("rate"), "dose": dose, "name": e["name"], "drug_class": e.get("drug_class"),
            "dose_available": bool(dose.get("dose_available", False))}


def _differs(a, b, rel_tol):
    if (a is None) != (b is None):
        return True
    if a is None:
        return False
    ra, rb = a["rate"], b["rate"]
    if ra is None or rb is None:
        return ra is not rb
    return abs(ra - rb) > rel_tol * max(abs(ra), 1e-12)


def decision_windows(changes, tolerance_minutes):
    """Change points → decision windows: a window opens at the first change and spans at most ``tolerance_minutes``."""
    windows, current = [], []
    for e in changes:
        if current and e["t"] - current[0]["t"] > tolerance_minutes:
            windows.append(current)
            current = []
        current.append(e)
    if current:
        windows.append(current)
    return windows


def decisions(med_events, config):
    """→ list of decision dicts in stay order.

    decision = {"t_first", "cutoff", "rows": [...], "events": [...], "regimen_after": {...}}; ``rows`` is empty when the
    window's changes cancel out (e.g. started and stopped inside the window) — such a window is not a decision.
    A row = {"concept_id", "name", "drug_class", "action_type", "before", "after", "t_last", "since_previous",
             "direction", "dose_available", "source_row_ids"}.
    """
    changes = sorted((e for e in med_events if e["event_type"] in CHANGE_EVENT_TYPES and e["route"] == "IV_continuous"
                      and e.get("executed", True)), key=lambda e: (e["t"], e["concept_id"], e["event_type"]))
    regimen = {}
    out = []
    for window in decision_windows(changes, config.decision_window_minutes):
        before = dict(regimen)
        for e in window:
            state = _state(e)
            if state is None:
                regimen.pop(e["concept_id"], None)
            else:
                regimen[e["concept_id"]] = state
        rows = []
        for concept in sorted(set(before) | set(regimen)):
            a, z = before.get(concept), regimen.get(concept)
            if not _differs(a, z, config.rate_relative_tolerance):
                continue
            own = [e for e in window if e["concept_id"] == concept]
            kind = "start" if a is None else "stop" if z is None else "rate_change"
            ref = z or a
            direction = None
            if kind == "rate_change" and a["rate"] is not None and z["rate"] is not None:
                direction = "UP" if z["rate"] > a["rate"] else "DOWN"
            rows.append({"concept_id": concept, "name": ref["name"], "drug_class": ref["drug_class"], "action_type": kind,
                         "before": a, "after": z, "t_last": max(e["t"] for e in own) if own else window[-1]["t"],
                         "since_previous": next((e.get("minutes_since_previous_episode") for e in own
                                                 if e["event_type"] == "INFUSION_START" and e.get("minutes_since_previous_episode") is not None), None),
                         "direction": direction,
                         "dose_available": all(s["dose_available"] for s in (a, z) if s is not None),
                         "source_row_ids": sorted({e["source_row_id"] for e in own})})
        rows.sort(key=lambda r: (r["t_last"], r["name"]))
        out.append({"t_first": window[0]["t"], "cutoff": window[-1]["t"], "rows": rows, "events": window,
                    "regimen_after": dict(regimen)})
    return out


def render_decision_row(row, cutoff):
    """Model-visible row of one decision: drug, action type, rate before → after."""
    a, z = row["before"], row["after"]
    ref = z or a
    dose = (ref or {}).get("dose") or {}
    std_unit = dose.get("rate_std_unit") if row["dose_available"] else None
    def std(s):
        return None if s is None or not s["dose_available"] else s["dose"].get("rate_std")
    def raw(s):
        return None if s is None else s["dose"].get("rate_raw")
    item = row["name"]
    if z is not None and (std(z) is not None or raw(z) is not None):
        unit = std_unit or z["dose"].get("rate_unit_raw") or ""
        item = f"{row['name']}: {fmt(std(z) if std(z) is not None else raw(z))} {unit}".rstrip()
    return {"action_type": row["action_type"], "administration_type": INFUSION_ADMINISTRATION_TYPE, "item": item, "route": INFUSION_ROUTE_TEXT,
            "minutes_from_cutoff": round(min(0.0, row["t_last"] - cutoff), 2),
            "rate_before": std(a), "rate_after": std(z), "rate_std_unit": std_unit,
            "rate_before_raw": raw(a), "rate_after_raw": raw(z), "rate_unit_raw": dose.get("rate_unit_raw"),
            "dose_available": bool(row["dose_available"]),
            "norepinephrine_equivalent": (z["dose"].get("nee") if z is not None and z["dose_available"] else None),
            "direction": row["direction"], "drug_class": row["drug_class"], "minutes_since_previous_episode": row["since_previous"]}


# ----------------------------------------------------------------------------- rendering of the history
def render_physiology(e):
    name, unit = CATALOG[catalog_key(e["target"], e.get("source"))]
    return {"category": PHYSIOLOGY_CATEGORY, "item": f"{name}: {fmt(e['value'])} {unit}"}


def history_events(events, exclude_ids, cutoff, ventilation, visible_key="available"):
    """Model-visible history in the 24 h before ``cutoff``; an event is visible when ``e[visible_key] <= cutoff``
    (``t`` = measurement time, the main setting; ``available`` = charting / entry time)."""
    lower = cutoff - HISTORY_MINUTES
    by_time = defaultdict(lambda: defaultdict(list))
    for e in events:
        if id(e) in exclude_ids or e["t"] < lower or e["t"] > cutoff or e[visible_key] > cutoff:
            continue
        kind = e["kind"]
        if kind == KIND_PHYSIOLOGY:
            if e.get("in_history", True):
                by_time[e["t"]]["physiology_measurements"].append(render_physiology(e))
        elif kind == KIND_MEDICATION:
            row = render_medication_row(e)
            collection = "inputs" if e["event_type"] == "TITRATE" else "medication_administrations"
            if collection == "inputs":
                row = {"category": "Medications", **row}
            by_time[e["t"]][collection].append(row)
        elif kind == KIND_LAB:
            by_time[e["t"]]["laboratory_results"].append({"category": LAB_CATEGORY, "item": e["item"]})
        elif kind == KIND_FLUID:
            by_time[e["t"]]["fluid_administrations"].append({"category": FLUID_CATEGORY_TEXT, "fluid_category": e["category"], "item": e["item"]})
        elif kind == KIND_INTERRUPTION:
            by_time[e["t"]]["infusion_interruptions"].append({"category": INTERRUPTION_CATEGORY_TEXT,
                                                              "item": f"{e['name']}: paused {fmt(e['duration_minutes'])} min"})
    for v in ventilation:
        start, end = max(v["t"], lower), min(v["end"], cutoff)
        if start <= cutoff and end >= lower:
            by_time[start]["respiratory_support"].append({"category": VENTILATION_CATEGORY_TEXT, "item": f"mechanical ventilation ({v['mode']}) running",
                                                         "end_hours_from_cutoff": hours(end - cutoff)})
    result = []
    for t in sorted(by_time):
        record = {"hours_from_cutoff": hours(t - cutoff), "end_hours_from_cutoff": None}
        for key, rows in sorted(by_time[t].items()):
            unique = {json_text(r): r for r in rows}
            record[key] = [unique[k] for k in sorted(unique)]
        result.append(record)
    return result


def current_physiology(physiology, cutoff, visible_key="available"):
    latest = {}
    for e in physiology:
        if cutoff - CURRENT_PHYSIOLOGY_MINUTES <= e["t"] <= cutoff and e[visible_key] <= cutoff and e.get("in_history", True):
            key = (e["t"], e.get("source") == "invasive")
            if e["target"] not in latest or key > latest[e["target"]][0]:
                latest[e["target"]] = (key, e)
    rows = []
    for target in TARGET_ORDER:
        hit = latest.get(target)
        rows.append({"target_id": target, "unit": TARGET_UNITS[target], "value": hit[1]["value"] if hit else None,
                     "recency_hours": hours(cutoff - hit[1]["t"]) if hit else None,
                     "source": (hit[1].get("source") if hit and target in BLOOD_PRESSURE_TARGETS else None)})
    return rows


def active_medications(regimen, cutoff, last_change):
    """Running infusions after the decision (from the regimen state), sorted by name."""
    rows = []
    for concept, s in regimen.items():
        dose = s["dose"]
        rows.append({"medication": s["name"], "last_action_type": "running", "route": INFUSION_ROUTE_TEXT,
                     "administration_type": INFUSION_ADMINISTRATION_TYPE, "drug_class": s["drug_class"],
                     "rate_std": dose.get("rate_std") if s["dose_available"] else None, "rate_std_unit": dose.get("rate_std_unit") if s["dose_available"] else None,
                     "last_event_hours_from_reference": hours(last_change.get(concept, cutoff) - cutoff)})
    return sorted(rows, key=lambda r: (r["medication"], r["last_event_hours_from_reference"]))


def static_context(stay):
    """Model-visible static block: demographics / admission fields + body size. Site / hospital stays a private task tag."""
    return {**stay["static_context"],
            "weight_kg": None if stay.get("weight_kg") is None else round(float(stay["weight_kg"]), 1),
            "height_cm": None if stay.get("height_cm") is None else round(float(stay["height_cm"]), 1)}


def ventilated_at(ventilation, t):
    return any(v["t"] <= t <= v["end"] for v in ventilation)


def _map_context(physiology, cutoff, *, visible_only):
    """Latest MAP at the cutoff and the 0.5–3 h pre-trend values.

    ``visible_only=True`` applies the availability rule (what the model can see: ``available <= cutoff``);
    ``visible_only=False`` uses measurement time only — the private stratification value, immune to the
    back-charting that hides the minutes before an event.
    """
    current, before = None, []
    for e in physiology:
        if e["target"] != "blood_pressure.mean" or (visible_only and e["available"] > cutoff):
            continue
        if cutoff - 180 <= e["t"] <= cutoff - 30:
            before.append(e["value"])
        if e["t"] <= cutoff and (current is None or (e["t"], e.get("source") == "invasive") > (current[0], current[2])):
            current = (e["t"], e["value"], e.get("source") == "invasive")
    return (current[1] if current and cutoff - current[0] <= CURRENT_PHYSIOLOGY_MINUTES else None), before


VASOPRESSOR_CLASS = "vasopressor_inotrope"
# Timeline minutes carry seconds (MIMIC) while time origins are drawn on a 0.1-min grid: an event that coincides with the
# origin up to float error is "after" it but rounds to a 0.0 h lead.  Every future lead is floored at 0.36 s.
MIN_LEAD_HOURS = 1e-4


def hours(minutes):
    return round(minutes / 60, 4)


def _drug_class(row):
    return row.get("drug_class") if row.get("drug_class") in DRUG_CLASSES else "other"


def lead(t, origin):
    return max(hours(t - origin), MIN_LEAD_HOURS)


def measurements(physiology, origin, end_minute):
    """Per-target observations in (origin, end_minute] with floored leads (contract order, eight targets)."""
    grouped = {t: [] for t in TARGET_ORDER}
    for e in sorted(physiology, key=lambda e: (e["t"], e.get("source") or "")):
        if origin < e["t"] <= end_minute and e["target"] in grouped:
            obs = {"lead_time_hours": lead(e["t"], origin), "value": e["value"]}
            if e["target"] in BLOOD_PRESSURE_TARGETS:
                obs["source"] = e["source"]
            grouped[e["target"]].append(obs)
    return [{"target_id": t, "unit": TARGET_UNITS[t], "observations": grouped[t]} for t in TARGET_ORDER]


# ----------------------------------------------------------------------------- regimen replay
def _changes(med_events):
    return sorted((e for e in med_events if e["event_type"] in CHANGE_EVENT_TYPES and e["route"] == "IV_continuous"
                   and e.get("executed", True)), key=lambda e: (e["t"], e["concept_id"], e["event_type"]))


def regimen_at(changes, t):
    """(regimen {concept → state}, last change minute per concept) after every change at or before ``t``."""
    regimen, last = {}, {}
    for e in changes:
        if e["t"] > t:
            break
        state = _state(e)
        if state is None:
            regimen.pop(e["concept_id"], None)
        else:
            regimen[e["concept_id"]] = state
        last[e["concept_id"]] = e["t"]
    return regimen, last


# ----------------------------------------------------------------------------- origins
def _rng(config, stay_key, kind):
    seed = hashlib.sha256(f"{config.origin_seed}\0{config.dataset_id}\0{stay_key}\0{kind}".encode()).hexdigest()
    return random.Random(int(seed[:16], 16))


def _shift_out_of_window(t, window_starts, width):
    """Move ``t`` to the end of a decision window that opened less than ``width`` minutes before it."""
    for start in window_starts:
        if start <= t < start + width:
            return start + width
        if start > t:
            break
    return t


def time_origins(stay, window_starts, config):
    lo, hi = config.min_history_minutes, stay["exit_minute"] - config.min_post_cutoff_minutes
    if hi <= lo or config.origins_time_per_stay <= 0:
        return []
    rng = _rng(config, stay["stay_key"], "time")
    out = set()
    for _ in range(config.origins_time_per_stay):
        t = _shift_out_of_window(round(rng.uniform(lo, hi), 1), window_starts, config.decision_window_minutes)
        if t <= hi:
            out.add(t)
    return sorted(out)


def decision_origins(stay, decision_list, config):
    lo, hi = config.min_history_minutes, stay["exit_minute"] - config.min_post_cutoff_minutes
    eligible = [d["cutoff"] for d in decision_list if d["rows"] and lo <= d["cutoff"] <= hi]
    if len(eligible) <= config.origins_decision_per_stay:
        return sorted(set(eligible))
    return sorted(set(_rng(config, stay["stay_key"], "decision").sample(eligible, config.origins_decision_per_stay)))


# ----------------------------------------------------------------------------- labels
def _member(row):
    after, before = row["after"], row["before"]
    if row["action_type"] in ("start", "stop"):
        action = row["action_type"]
    else:
        action = {"UP": "up", "DOWN": "down"}.get(row.get("direction") or "", "adjust")
    dose_ok = bool(row["dose_available"])
    def std(s):
        return None if s is None or not dose_ok else (s.get("dose") or {}).get("rate_std")
    ref = after or before or {}
    return {"concept_id": row["concept_id"], "drug_class": _drug_class(row), "action": action, "dose_available": dose_ok,
            "rate_before": std(before), "rate_after": std(after),
            "rate_std_unit": (ref.get("dose") or {}).get("rate_std_unit") if dose_ok else None, "dose_bin": row.get("dose_bin")}


def build_label(*, origin, origin_type, stay, decision_list, med_events, fluids, physiology):
    exit_minute, exit_type = stay["exit_minute"], stay.get("exit_type", "ICU_TRANSFER")
    exit_within = exit_minute - origin <= HORIZON_MINUTES
    end = exit_minute if exit_within else origin + HORIZON_MINUTES
    future = []
    for d in decision_list:
        if not d["rows"] or d["t_first"] <= origin:
            continue
        if d["t_first"] > end or (exit_within and d["t_first"] >= exit_minute):
            break
        future.append({"time_hours": lead(d["t_first"], origin), "members": [_member(r) for r in d["rows"]]})
    if future:
        nd = {"status": "DECISION", "time_hours": future[0]["time_hours"], "time_bin": decision_time_bin(future[0]["time_hours"] * 60),
              "members": future[0]["members"]}
    else:
        nd = {"status": "ICU_EXIT_FIRST" if exit_within else "NONE_WITHIN_HORIZON", "time_hours": None, "time_bin": None, "members": []}
    boluses = [{"time_hours": lead(e["t"], origin), "concept_id": e["concept_id"], "drug_class": _drug_class(e)}
               for e in med_events if e["event_type"] == "BOLUS" and origin < e["t"] <= end]
    fluid_rows = [{"time_hours": lead(e["t"], origin), "fluid_category": e["category"], "amount": e.get("amount"),
                   "rate": e.get("rate"), "unit": e.get("unit") or ""} for e in fluids if origin < e["t"] <= end]
    end_hours = lead(end, origin)
    return {"schema_version": LABEL_SCHEMA, "origin_type": origin_type, "horizon_end_hours": end_hours,
            "terminal": {"event_type": exit_type if exit_within else "NONE", "time_hours": end_hours if exit_within else None},
            "next_decision": nd, "future_decisions": future,
            "future_co_interventions": {"boluses": boluses, "fluids": fluid_rows},
            "future_measurements": measurements(physiology, origin, end)}


# ----------------------------------------------------------------------------- input
def render_input(*, stay, events, ventilation, physiology, regimen, last_change, last_decision, origin, visible_key):
    current = current_physiology(physiology, origin, visible_key)
    last = None
    if last_decision is not None:
        last = {"minutes_before_origin": round(origin - last_decision["cutoff"], 2),
                "medication_administrations": [render_decision_row(r, last_decision["cutoff"]) for r in last_decision["rows"]]}
    return {"static_context": static_context(stay), "history_window_hours": HISTORY_MINUTES / 60,
            "hours_since_icu_admission": hours(max(origin, 0.0)),
            "history_events": history_events(events, set(), origin, ventilation, visible_key),
            "current_physiology": current, "active_medications": active_medications(regimen, origin, last_change),
            "last_decision": last, "prediction_knots_hours": list(PREDICTION_GRID_HOURS)}


# ----------------------------------------------------------------------------- tags
def _latest_minutes(physiology, target, origin, visible_key):
    ts = [e["t"] for e in physiology if e["target"] == target and e["t"] <= origin and e[visible_key] <= origin]
    return origin - max(ts) if ts else None


def compute_task_tags(*, config, stay, origin, origin_type, public_input, label, decision_list, regimen, physiology, ventilation,
                    classifier, density_per_day):
    past = [d for d in decision_list if d["rows"] and origin - 360 < d["cutoff"] <= origin]
    last = max((d["cutoff"] for d in decision_list if d["rows"] and d["cutoff"] <= origin), default=None)
    since = None if last is None else origin - last
    running = sorted({s.get("drug_class") or "other" for s in regimen.values()})
    current_map, _ = _map_context(physiology, origin, visible_only=False)
    visible_map, _ = _map_context(physiology, origin, visible_only=True)
    glucose_age = _latest_minutes(physiology, GLUCOSE, origin, "t")
    nd = label["next_decision"]
    n_future = len(label["future_decisions"])
    site = stay.get("site") or {}
    return {
        "schema_version": TAG_SCHEMA, "library": config.source, "origin_type": origin_type,
        # history-only (legal for stratified sampling)
        "decisions_past_6h": len(past),
        "activity_bin": _bin(len(past), (0, 2, 10**9), ("0", "1_2", "ge_3")),
        "minutes_since_last_decision": None if since is None else round(since, 1),
        "since_last_decision_bin": "never" if since is None else _bin(since, (10, 120, 360, 10**9), ("le_10m", "10m_2h", "2h_6h", "gt_6h")),
        "running_infusions": len(regimen),
        "running_bin": _bin(len(regimen), (0, 1, 10**9), ("none", "1", "ge_2")),
        "running_classes": running,
        "on_vasopressor": VASOPRESSOR_CLASS in running,
        "running_group": "none" if not regimen else ("vasopressor" if VASOPRESSOR_CLASS in running else "other_infusion"),
        "stay_elapsed_bin": _bin(origin / 60, (24, 72, 10**9), ("lt_1d", "1_3d", "gt_3d")),
        "ventilated": ventilated_at(ventilation, origin),
        "map_stratum": map_stratum(current_map),
        "map_backcharted": (current_map is not None and (visible_map is None or abs(current_map - visible_map) > 1e-9)),
        "glucose_recency_bin": "never" if glucose_age is None else _bin(glucose_age / 60, (1, 3, 6, 10**9), ("le_1h", "1_3h", "3_6h", "gt_6h")),
        "current_physiology_missing": sum(1 for p in public_input["current_physiology"] if p["value"] is None),
        "icu_unit": (stay.get("static_context") or {}).get("icu_unit") or "UNKNOWN",
        "hospital": stay["hospital_key"], "hospital_bed_size": site.get("bed_size", "UNKNOWN"),
        "hospital_teaching": site.get("teaching", "UNKNOWN"), "hospital_unit_quality": site.get("unit_quality") or "UNKNOWN",
        # outcome-defined (post-hoc strata only)
        "next_decision_status": nd["status"],
        "next_decision_time_bin": nd["time_bin"] if nd["time_bin"] is not None else nd["status"].lower(),
        "next_action_type": _single(m["action"] for m in nd["members"]),
        "next_drug_class": _single(m["drug_class"] for m in nd["members"]),
        "next_n_members": len(nd["members"]),
        "n_future_decisions": n_future,
        "future_decisions_bin": _bin(n_future, (0, 1, 10**9), ("0", "1", "ge_2")),
        "future_classes_started": sorted({m["drug_class"] for d in label["future_decisions"] for m in d["members"] if m["action"] == "start"}),
        "glucose_gold_available": any(g["observations"] for g in label["future_measurements"] if g["target_id"] == GLUCOSE),
        "stay_decision_density_per_day": round(density_per_day, 2),
        "stay_density_bin": _bin(density_per_day, (0, 2, 10, 10**9), ("none", "sparse_le2", "moderate_2_10", "dense_gt10")),
        "stay_length_bin": _bin(stay["exit_minute"] / 60, (24, 72, 168, 10**9), ("lt_1d", "1_3d", "3_7d", "gt_7d")),
    }


# ----------------------------------------------------------------------------- samples
def build_samples(stay, events, config, dataset_id, classifier=None, dose_bins=None, *, with_available=False):
    """Yield (public, private, provenance, public_available | None) per origin of one stay."""
    classifier = classifier or DrugClassifier()
    med = [e for e in events if e["kind"] == KIND_MEDICATION]
    physiology = [e for e in events if e["kind"] == KIND_PHYSIOLOGY]
    fluids = [e for e in events if e["kind"] == KIND_FLUID]
    ventilation = [e for e in events if e["kind"] == KIND_VENTILATION]
    decision_list = decisions(med, config)
    for d in decision_list:
        for r in d["rows"]:
            ref = r["after"] or r["before"]
            r["dose_bin"] = (dose_bins.bin(r["concept_id"], (ref.get("dose") or {}).get("rate_std"))
                             if dose_bins and ref is not None and r["dose_available"] else None)
    changes = _changes(med)
    starts = [d["t_first"] for d in decision_list]
    stay_days = max(stay["exit_minute"], 1.0) / 1440
    density = sum(1 for d in decision_list if d["rows"] and 0 <= d["t_first"] <= stay["exit_minute"]) / stay_days
    origins = [(t, "time") for t in time_origins(stay, starts, config)] + [(t, "post_decision") for t in decision_origins(stay, decision_list, config)]
    item_index = 0
    for origin, origin_type in sorted(origins):
        regimen, last_change = regimen_at(changes, origin)
        completed = [d for d in decision_list if d["rows"] and d["cutoff"] <= origin]
        last_decision = completed[-1] if completed else None
        public_input = render_input(stay=stay, events=events, ventilation=ventilation, physiology=physiology, regimen=regimen,
                                    last_change=last_change, last_decision=last_decision, origin=origin, visible_key=config.visible_key)
        if all(r["value"] is None for r in public_input["current_physiology"]):
            continue   # not even a persistence forecast is possible
        label = build_label(origin=origin, origin_type=origin_type, stay=stay, decision_list=decision_list, med_events=med,
                               fluids=fluids, physiology=physiology)
        sample_id = "jab7_" + config.source + "_" + hashlib.sha256(
            f"{dataset_id}\0{stay['stay_key']}\0{origin}\0{origin_type}".encode()).hexdigest()[:24]
        tags = compute_task_tags(config=config, stay=stay, origin=origin, origin_type=origin_type, public_input=public_input, label=label,
                               decision_list=decision_list, regimen=regimen, physiology=physiology, ventilation=ventilation,
                               classifier=classifier, density_per_day=density)
        public = {"sample_id": sample_id, "input": public_input}
        available = None
        if with_available:
            available = {"sample_id": sample_id, "input": render_input(
                stay=stay, events=events, ventilation=ventilation, physiology=physiology, regimen=regimen, last_change=last_change,
                last_decision=last_decision, origin=origin, visible_key="available")}
        private = {"sample_id": sample_id, "episode_index": 0, "item_index": item_index, "elapsed_hours": hours(origin),
                   "label": label, "task_tags": tags}
        provenance = {"sample_id": sample_id, "stay_key": stay["stay_key"], "patient_key": stay["patient_key"],
                      "admission_key": stay["admission_key"], "hospital_key": stay["hospital_key"], "origin_minute": origin,
                      "origin_type": origin_type, "last_decision_cutoff": last_decision["cutoff"] if last_decision else None,
                      "next_decision_source_row_ids": next((sorted({rid for r in d["rows"] for rid in r["source_row_ids"]})
                                                            for d in decision_list if d["rows"] and d["t_first"] > origin), [])
                      if label["next_decision"]["status"] == "DECISION" else []}
        yield public, private, provenance, available
        item_index += 1


__all__ = ["MIN_LEAD_HOURS", "active_medications", "build_label", "build_samples", "compute_task_tags", "current_physiology", "decision_origins",
           "decision_windows", "decisions", "history_events", "measurements", "regimen_at", "render_decision_row", "render_input",
           "render_physiology", "static_context", "time_origins", "ventilated_at"]
