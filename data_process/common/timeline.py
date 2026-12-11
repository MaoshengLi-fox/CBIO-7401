"""Unified stay timeline: event constructors and the one medication state machine.

Every library adapter normalises its raw rows into ``DrugRecord`` objects (one per
documented administration interval or single dose) and hands them, per
``(stay, drug identity)``, to :func:`interval_events`.  The rules that decide what is
a start, a restart, a titration, a stop, a bolus or a short interruption live *only*
here (``docs/DATA_PIPELINE.md``):

* consecutive intervals that touch (gap ≤ ``gap_tolerance``) are one infusion; a rate
  change across the join is a ``TITRATE`` (direction UP/DOWN);
* a gap in ``(gap_tolerance, restart_gap]`` is an ``INTERRUPTION`` (bag/pump change,
  transport): no STOP, no START, a single interruption event with its duration;
* a gap > ``restart_gap`` ends the infusion episode (``STOP``) and the next interval opens a new
  episode (``INFUSION_START`` with ``minutes_since_previous_episode`` set);
* single doses are ``BOLUS`` events and never touch the infusion chain.

eICU pump snapshots are turned into intervals first (:func:`snapshots_to_intervals`,
zero-order hold), so the 60-minute rule is the same code in all three libraries.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math

from .contract import (BLOOD_PRESSURE_TARGETS, EVENT_TYPE_TO_ACTION_TYPE, INFUSION_ADMINISTRATION_TYPE,
                          INFUSION_ROUTE_TEXT, KIND_FLUID, KIND_INTERRUPTION, KIND_LAB, KIND_MEDICATION, KIND_PHYSIOLOGY,
                          KIND_VENTILATION, MAINTENANCE_TYPE, TARGET_UNITS)
from .util import fmt


@dataclass
class DrugRecord:
    """One documented administration: an interval with a constant rate, or a single dose."""
    start: float                      # minutes from ICU admission
    end: float | None                 # None / == start for a single dose
    rate: float | None                # comparison rate (standardised when available, else raw)
    single_dose: bool
    row_id: str
    dose: dict = field(default_factory=dict)   # rate_raw, rate_unit_raw, rate_std, rate_std_unit, dose_available, nee
    amount: float | None = None       # single dose amount
    amount_unit: str = ""
    route: str = "IV_continuous"
    executed: bool = True


def rates_differ(a, b, rel_tol):
    if a is None or b is None:
        return False
    return not math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-12)


def _comparable(prev_dose, record):
    """A titration needs dose evidence on both sides (eICU ml/hr rows only prove running / stopped)."""
    return bool(prev_dose.get("dose_available", True)) and bool(record.dose.get("dose_available", True))


def interval_events(records, *, restart_gap_minutes=60.0, gap_tolerance_minutes=1.0, rel_tol=0.01, audit=None,
                    short_infusion_minutes=0.0):
    """Yield event dicts for one (stay, drug): the shared medication state machine.

    Each yielded dict has ``type`` (INFUSION_START / TITRATE / STOP / BOLUS / INTERRUPTION), ``t`` (minutes),
    ``row_id``, ``dose`` (the record's dose fields), ``rate``, ``rate_prev``, ``direction`` (TITRATE only),
    ``duration`` (INTERRUPTION only) and ``since_previous`` (INFUSION_START of a later episode).

    ``short_infusion_minutes`` > 0: an infusion chain that runs for at most that long with no
    titration or interruption (an antibiotic piggyback, a "Kurzinfusion", IV acetaminophen)
    is a single dose in intent, not a continuous infusion — it is emitted as one ``BOLUS``
    (route ``IV_intermittent``) at its start instead of a START/STOP pair.
    """
    events = list(_interval_events(records, restart_gap_minutes=restart_gap_minutes, gap_tolerance_minutes=gap_tolerance_minutes,
                                   rel_tol=rel_tol, audit=audit))
    if short_infusion_minutes and short_infusion_minutes > 0:
        events = _collapse_short_infusions(events, short_infusion_minutes, audit if audit is not None else Counter())
    yield from events


def _collapse_short_infusions(events, limit, audit):
    out, chain = [], []
    for ev in events:
        if ev["type"] == "BOLUS":
            out.append(ev)
            continue
        chain.append(ev)
        if ev["type"] == "STOP":
            start = chain[0]
            plain = len(chain) == 2 and start["type"] == "INFUSION_START"
            if plain and ev["t"] - start["t"] <= limit:
                audit["events:short_infusion_as_BOLUS"] += 1
                out.append({"type": "BOLUS", "t": start["t"], "row_id": start["row_id"], "dose": dict(start.get("dose") or {}),
                            "rate": start.get("rate"), "rate_prev": None, "amount": None, "amount_unit": "", "route": "IV_intermittent",
                            "duration": ev["t"] - start["t"]})
            else:
                out.extend(chain)
            chain = []
    out.extend(chain)
    return sorted(out, key=lambda e: (e["t"], e["type"] != "BOLUS"))


def _interval_events(records, *, restart_gap_minutes, gap_tolerance_minutes, rel_tol, audit):
    audit = audit if audit is not None else Counter()
    records = [r for r in records if r.executed]
    for r in sorted((r for r in records if r.single_dose), key=lambda r: (r.start, r.row_id)):
        audit["events:BOLUS"] += 1
        yield {"type": "BOLUS", "t": r.start, "row_id": r.row_id, "dose": dict(r.dose), "rate": None, "rate_prev": None,
               "amount": r.amount, "amount_unit": r.amount_unit, "route": r.route}
    chain = sorted((r for r in records if not r.single_dose and r.rate is not None and r.rate > 0 and r.end is not None and r.end > r.start),
                   key=lambda r: (r.start, r.end, r.row_id))
    prev_end = prev_rate = None
    prev_dose = {}
    ever_positive = False
    for r in chain:
        if prev_end is None:
            audit["events:INFUSION_START"] += 1
            yield _ev("INFUSION_START", r.start, r, None)
        else:
            gap = r.start - prev_end
            if gap <= gap_tolerance_minutes:
                if _comparable(prev_dose, r) and rates_differ(prev_rate, r.rate, rel_tol):
                    audit["events:TITRATE"] += 1
                    yield _ev("TITRATE", r.start, r, prev_rate, direction="UP" if r.rate > prev_rate else "DOWN")
            elif gap <= restart_gap_minutes:
                audit["events:INTERRUPTION"] += 1
                yield {"type": "INTERRUPTION", "t": prev_end, "row_id": r.row_id, "dose": dict(prev_dose), "rate": prev_rate,
                       "rate_prev": prev_rate, "duration": gap, "route": r.route}
                if _comparable(prev_dose, r) and rates_differ(prev_rate, r.rate, rel_tol):
                    audit["events:TITRATE_after_interruption"] += 1
                    yield _ev("TITRATE", r.start, r, prev_rate, direction="UP" if r.rate > prev_rate else "DOWN")
            else:
                audit["events:STOP"] += 1
                yield {"type": "STOP", "t": prev_end, "row_id": r.row_id, "dose": dict(prev_dose), "rate": prev_rate,
                       "rate_prev": prev_rate, "route": r.route}
                audit["events:INFUSION_START_after_episode"] += 1
                yield dict(_ev("INFUSION_START", r.start, r, None), since_previous=gap)
        ever_positive = True
        prev_end = max(prev_end, r.end) if prev_end is not None else r.end
        prev_rate, prev_dose = r.rate, r.dose
    if ever_positive:
        audit["events:STOP"] += 1
        yield {"type": "STOP", "t": prev_end, "row_id": chain[-1].row_id, "dose": dict(prev_dose), "rate": prev_rate,
               "rate_prev": prev_rate, "route": chain[-1].route}


def _ev(kind, t, record, rate_prev, direction=None):
    return {"type": kind, "t": t, "row_id": record.row_id, "dose": dict(record.dose), "rate": record.rate,
            "rate_prev": rate_prev, "direction": direction, "route": record.route, "since_previous": None}


def snapshots_to_intervals(snapshots, *, end_minute, default_hold_minutes=60.0):
    """eICU pump snapshots ``(t, rate, dose, row_id)`` → ``DrugRecord`` intervals (zero-order hold).

    A positive snapshot runs until the next snapshot of the same drug (whatever its
    rate); the last positive snapshot runs for ``default_hold_minutes`` (median eICU
    snapshot spacing) capped at ``end_minute``.  Zero snapshots produce no interval, so
    the gap logic of :func:`interval_events` decides between interruption and stop.
    """
    rows = sorted(snapshots, key=lambda s: (s[0], s[3]))
    out = []
    for i, (t, rate, dose, row_id) in enumerate(rows):
        if rate is None or rate <= 0:
            continue
        nxt = rows[i + 1][0] if i + 1 < len(rows) else None
        end = nxt if nxt is not None else min(t + default_hold_minutes, end_minute)
        if end <= t:
            continue
        out.append(DrugRecord(start=t, end=min(end, end_minute), rate=rate, single_dose=False, row_id=str(row_id), dose=dict(dose)))
    return out


# ----------------------------------------------------------------------------- event constructors
def physiology_event(stay_key, t, target, value, *, available=None, source=None, row_id, in_history=True, sparse=False):
    if target in BLOOD_PRESSURE_TARGETS and source not in ("invasive", "noninvasive"):
        raise ValueError("blood pressure events must carry source invasive/noninvasive")
    return {"kind": KIND_PHYSIOLOGY, "stay_key": stay_key, "t": t, "available": t if available is None else available,
            "target": target, "value": round(float(value), 2), "source": source, "in_history": in_history, "sparse": sparse,
            "source_row_id": str(row_id)}


def lab_event(stay_key, t, analyte, value, unit, *, available=None, row_id, display=None, source=None):
    text = f"{display or analyte}: {fmt(value)} {unit}".rstrip()
    return {"kind": KIND_LAB, "stay_key": stay_key, "t": t, "available": t if available is None else available,
            "analyte": analyte, "value": float(value), "unit": unit, "item": text, "source": source, "source_row_id": str(row_id)}


def medication_event(stay_key, ev, *, concept_id, name, drug_class=None, executed=True):
    """Timeline medication event from a state-machine event ``ev`` (see :func:`interval_events`)."""
    dose = dict(ev.get("dose") or {})
    kind = ev["type"]
    if kind == "INTERRUPTION":
        return {"kind": KIND_INTERRUPTION, "stay_key": stay_key, "t": ev["t"], "available": ev["t"], "concept_id": concept_id,
                "name": name, "duration_minutes": round(float(ev["duration"]), 2), "rate": ev.get("rate"),
                "drug_class": drug_class, "source_row_id": str(ev["row_id"])}
    if kind == "BOLUS":
        route = ev.get("route") or "other"
        if ev.get("amount") is not None:
            amount, unit = readable_amount(ev["amount"], ev.get("amount_unit", ""))
            item = f"{name}: {fmt(amount)} {unit}".rstrip()
        elif dose.get("rate_std") is not None and ev.get("duration"):
            item = f"{name}: {fmt(dose['rate_std'])} {dose.get('rate_std_unit') or ''} over {fmt(ev['duration'])} min"
        else:
            item = name
        return {"kind": KIND_MEDICATION, "stay_key": stay_key, "t": ev["t"], "available": ev["t"], "event_type": "BOLUS",
                "action_type": EVENT_TYPE_TO_ACTION_TYPE["BOLUS"], "concept_id": concept_id, "name": name, "item": item,
                "route": route, "administration_type": BOLUS_ADMINISTRATION_TYPES.get(route, MAINTENANCE_TYPE),
                "direction": None, "rate": None, "rate_prev": None, "dose": dose, "dose_available": False,
                "drug_class": drug_class, "executed": executed, "source_row_id": str(ev["row_id"])}
    shown, unit = display_rate(dose, fallback=ev.get("rate"))
    item = f"{name}: {fmt(shown)} {unit}".rstrip() if shown is not None else name
    return {"kind": KIND_MEDICATION, "stay_key": stay_key, "t": ev["t"], "available": ev["t"], "event_type": kind,
            "action_type": EVENT_TYPE_TO_ACTION_TYPE[kind], "concept_id": concept_id, "name": name, "item": item,
            "route": "IV_continuous", "administration_type": INFUSION_ADMINISTRATION_TYPE, "direction": ev.get("direction"),
            "rate": ev.get("rate"), "rate_prev": ev.get("rate_prev"), "dose": dose,
            "dose_available": bool(dose.get("dose_available", False)), "drug_class": drug_class, "executed": executed,
            "minutes_since_previous_episode": (round(float(ev["since_previous"]), 1) if ev.get("since_previous") is not None else None),
            "source_row_id": str(ev["row_id"])}


BOLUS_ADMINISTRATION_TYPES = {"IV_push": "IV Push", "IV_intermittent": "IV Intermittent Infusion", "SC": "Subcutaneous",
                              "PO": MAINTENANCE_TYPE, "transdermal": "Transdermal Patch", "other": MAINTENANCE_TYPE}
_UNREADABLE_RAW = ("g/", "mol")   # SICdb records grams and moles per minute; show the standardised value instead


def display_rate(dose, fallback=None):
    """(value, unit) for the model-visible item string: the documented raw rate when it is a clinician-readable unit,
    otherwise the standardised rate."""
    raw, raw_unit = dose.get("rate_raw"), (dose.get("rate_unit_raw") or "").casefold()
    if raw is not None and raw_unit and not raw_unit.startswith(_UNREADABLE_RAW[0]) and _UNREADABLE_RAW[1] not in raw_unit:
        return raw, dose.get("rate_unit_raw")
    if dose.get("rate_std") is not None:
        return dose["rate_std"], dose.get("rate_std_unit")
    if raw is not None:
        return raw, dose.get("rate_unit_raw") or ""
    return fallback, ""


def readable_amount(amount, unit):
    """Single-dose amounts in clinician units (SICdb stores grams: 0.0075 g → 7.5 mg; 0.0001 g → 100 mcg)."""
    u = (unit or "").strip().casefold()
    if u == "g" and amount is not None:
        if amount >= 1:
            return round(amount, 4), "g"
        if amount >= 0.001:
            return round(amount * 1e3, 4), "mg"
        return round(amount * 1e6, 4), "mcg"
    return amount, unit


def fluid_event(stay_key, t, category, name, *, amount=None, rate=None, unit="", row_id, available=None):
    parts = [name]
    if rate is not None:
        parts.append(f"{fmt(rate)} {unit}".rstrip())
    elif amount is not None:
        parts.append(f"{fmt(amount)} {unit}".rstrip())
    return {"kind": KIND_FLUID, "stay_key": stay_key, "t": t, "available": t if available is None else available,
            "category": category, "name": name, "amount": amount, "rate": rate, "unit": unit,
            "item": ": ".join(parts) if len(parts) > 1 else name, "source_row_id": str(row_id)}


def ventilation_event(stay_key, start, end, *, mode="invasive", row_id):
    return {"kind": KIND_VENTILATION, "stay_key": stay_key, "t": start, "available": start, "end": end, "mode": mode,
            "source_row_id": str(row_id)}


def render_medication_row(e, *, with_dose=True, cutoff=None):
    """Model-visible row for one timeline medication *event* (history). Decision rows are rendered by ``cut.render_decision_row``."""
    row = {"action_type": e["action_type"], "administration_type": e["administration_type"], "item": e["item"],
           "route": INFUSION_ROUTE_TEXT if e["route"] == "IV_continuous" else e["route"]}
    if cutoff is not None:
        row["minutes_from_cutoff"] = round(min(0.0, e["t"] - cutoff), 2)
    if with_dose and e["event_type"] != "BOLUS":
        dose = e.get("dose") or {}
        std = dose.get("rate_std") if dose.get("dose_available") else None
        kind = e["event_type"]
        row.update({
            "rate_before": None if kind == "INFUSION_START" else (e.get("rate_prev") if kind == "TITRATE" else std if std is not None else e.get("rate")),
            "rate_after": None if kind == "STOP" else std,
            "rate_std_unit": dose.get("rate_std_unit"),
            "rate_before_raw": None, "rate_after_raw": None if kind == "STOP" else dose.get("rate_raw"), "rate_unit_raw": dose.get("rate_unit_raw"),
            "dose_available": bool(dose.get("dose_available", False)), "norepinephrine_equivalent": None if kind == "STOP" else dose.get("nee"),
            "direction": e.get("direction"), "drug_class": e.get("drug_class"),
            "minutes_since_previous_episode": e.get("minutes_since_previous_episode") if kind == "INFUSION_START" else None})
    return row


__all__ = ["DrugRecord", "fluid_event", "interval_events", "lab_event", "medication_event", "physiology_event",
           "rates_differ", "render_medication_row", "snapshots_to_intervals", "ventilation_event", "TARGET_UNITS"]
