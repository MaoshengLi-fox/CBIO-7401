"""Properties of a built dataset that make treatment effects hard to learn (paper §4, Table 3), measured on the canonical
timeline of one split's stays — no model involved.

    python -m data_process properties --dataset-root data/jab_mimic_v7 [--work-root <builder work dir; default: the manifest's canonical_store>]
                                      [--split test] [--max-stays N] --output runs/v7/data/mimic/properties.json

Per stay (``stay_properties``), summed over the split (``aggregate``):

* **D1 density** — measurements of the eight targets per stay-hour (pooled and per-stay median, per target and any target);
  decisions per stay-hour and the gap between consecutive decisions.
* **D2 confounding by indication** — for every decision member of a class with an expected effect on a target
  (``drug_classes.EXPECTED_DIRECTION``): was such a target measured within 15 / 30 / 60 min before the decision
  (measurement time), and had that measurement been charted by the decision (charting time)?
* **D4 documentation delay** — charting − measurement time of every target measurement (share delayed, quantiles of the
  delay); at the stay's time origins (``cut.time_origins``), the share where the newest measured value of a target had not
  been charted at the origin, and how much older the newest charted value is then.
* **D5 brief infusion interruptions** — interruptions (≤ 60 min, the infusion resumes) during the stay, those during which no
  other infusion changed, and a pre-trend balance check: MAP and heart-rate change over the 60 min before the interruption
  vs control moments on the same drug class (running, no change or interruption within ±60 min), matched on the current
  MAP decile; interruptions whose pre-trend lies more than 2 SD from their matched controls are excluded.

SICdb records no charting time (charting = measurement), so its D4 is reported as not available.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from rxphys.contract.drug_classes import EXPECTED_DIRECTION

from .build_config import BuildConfig
from .contract import KIND_INTERRUPTION, KIND_MEDICATION, KIND_PHYSIOLOGY, TARGET_ORDER
from .cut import _changes, decisions, regimen_at, time_origins

WINDOWS = (15, 30, 60)
PRETREND_MINUTES = 60
STALE_MINUTES = 30                 # a value is "current" at a time if measured within the last 30 min
CONTROL_GRID_MINUTES = 60
CONTROL_CLEAR_MINUTES = 60
BALANCE_Z = 2.0
MAP, HR = "blood_pressure.mean", "heart_rate"


def relevant_targets(drug_class: str) -> set[str]:
    return {t for t, s in EXPECTED_DIRECTION.get(drug_class, {}).items() if s}


def _latest(series: list[tuple[float, float, float]], t: float, *, charted: bool = False, within: float | None = None):
    """(time, value) of the newest measurement at or before ``t`` (by charting time when ``charted``)."""
    best = None
    for tm, av, v in series:
        if tm > t:
            break
        if charted and av > t:
            continue
        best = (tm, v)
    if best and within is not None and t - best[0] > within:
        return None
    return best


def stay_properties(stay: dict, events: list[dict], config: BuildConfig) -> dict:
    """Counts and samples of one stay (merged across stays by :func:`aggregate`)."""
    exit_m = float(stay["exit_minute"])
    physio = [e for e in events if e["kind"] == KIND_PHYSIOLOGY and e["target"] in TARGET_ORDER and 0 <= e["t"] <= exit_m]
    series = defaultdict(list)
    for e in sorted(physio, key=lambda e: e["t"]):
        series[e["target"]].append((e["t"], e.get("available", e["t"]), e["value"]))
    med = [e for e in events if e["kind"] == KIND_MEDICATION]
    dec = [d for d in decisions(med, config) if d["rows"] and 0 <= d["t_first"] <= exit_m]
    out = {"hours": exit_m / 60, "measurements": {t: len(series[t]) for t in TARGET_ORDER},
           "measurement_times": len({round(e["t"], 3) for e in physio}), "decisions": len(dec),
           "decision_gaps": [b["t_first"] - a["t_first"] for a, b in zip(dec, dec[1:])]}

    # D2 — relevant target measured / charted before each decision member
    d2 = defaultdict(Counter)
    for d in dec:
        t0 = d["t_first"]
        for row in d["rows"]:
            cls = row["drug_class"] or "other"
            targets = relevant_targets(cls)
            if not targets:
                continue
            c = d2[cls]
            c["members"] += 1
            for w in WINDOWS:
                obs = [(tm, av) for tg in targets for tm, av, _ in series[tg] if t0 - w <= tm <= t0]
                c[f"measured_{w}"] += bool(obs)
                c[f"charted_{w}"] += any(av <= t0 for _, av in obs)
    out["d2"] = {k: dict(v) for k, v in d2.items()}

    # D4 — charting delay of every measurement; newest value not yet charted at the time origins
    out["delays"] = {t: [av - tm for tm, av, _ in series[t]] for t in TARGET_ORDER}
    origins = time_origins(stay, [d["t_first"] for d in decisions(med, config)], config)
    d4 = defaultdict(Counter)
    gaps = defaultdict(list)
    for o in origins:
        for t in TARGET_ORDER:
            m = _latest(series[t], o)
            if m is None:
                continue
            c = _latest(series[t], o, charted=True)
            d4[t]["origins"] += 1
            if c is None or c[0] < m[0]:
                d4[t]["not_charted"] += 1
                gaps[t].append(m[0] - c[0] if c else math.inf)
    out["d4_origins"] = {t: dict(v) for t, v in d4.items()}
    out["d4_gaps"] = {t: [g for g in v if math.isfinite(g)] for t, v in gaps.items()}

    # D5 — interruptions, other drugs unchanged, pre-trends of interruptions and control moments
    changes = _changes(med)
    inter = [e for e in events if e["kind"] == KIND_INTERRUPTION and 0 <= e["t"] <= exit_m]

    def pretrend(t):
        res = {}
        for tg in (MAP, HR):
            now, before = _latest(series[tg], t, within=STALE_MINUTES), _latest(series[tg], t - PRETREND_MINUTES, within=STALE_MINUTES)
            res[tg] = (now[1] - before[1]) if now and before else None
        res["map_now"] = (_latest(series[MAP], t, within=STALE_MINUTES) or (None, None))[1]
        return res

    rows = []
    for e in inter:
        end = e["t"] + e["duration_minutes"]
        others = [c for c in changes if c["concept_id"] != e["concept_id"] and e["t"] <= c["t"] <= end]
        rows.append({"drug_class": e.get("drug_class") or "other", "duration": e["duration_minutes"], "others_unchanged": not others,
                     **pretrend(e["t"])})
    controls = []
    busy = sorted([c["t"] for c in changes] + [e["t"] for e in inter])
    s = PRETREND_MINUTES + CONTROL_GRID_MINUTES
    while s <= exit_m - CONTROL_CLEAR_MINUTES:
        if not any(abs(b - s) <= CONTROL_CLEAR_MINUTES for b in busy):
            regimen, _ = regimen_at(changes, s)
            for cls in {v["drug_class"] or "other" for v in regimen.values()}:
                controls.append({"drug_class": cls, **pretrend(s)})
        s += CONTROL_GRID_MINUTES
    out["d5_interruptions"], out["d5_controls"] = rows, controls
    return out


def _q(values, qs=(0.5, 0.75, 0.9)):
    v = sorted(values)
    if not v:
        return None
    return {f"p{int(100 * q)}": round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 2) for q in qs}


def _smd(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    sd = math.sqrt((statistics.variance(a) + statistics.variance(b)) / 2) or 1e-9
    return round((statistics.mean(a) - statistics.mean(b)) / sd, 3)


def balance(rows: list[dict], controls: list[dict], min_controls: int = 20) -> dict:
    """Per drug class: SMD of the pre-trends before / after excluding interruptions far from their matched controls."""
    deciles = sorted(c["map_now"] for c in controls if c["map_now"] is not None)
    cuts = [deciles[int(len(deciles) * k / 10)] for k in range(1, 10)] if len(deciles) >= 10 else []

    def bin_of(v):
        return None if v is None else sum(v > c for c in cuts)

    pool = defaultdict(list)
    for c in controls:
        pool[(c["drug_class"], bin_of(c["map_now"]))].append(c)
    out = {}
    for cls in sorted({r["drug_class"] for r in rows}):
        rs = [r for r in rows if r["drug_class"] == cls and r["others_unchanged"]]
        cs = [c for c in controls if c["drug_class"] == cls]
        kept = []
        for r in rs:
            matched = pool.get((cls, bin_of(r["map_now"])), [])
            ok = len(matched) >= min_controls
            for tg in (MAP, HR):
                vals = [m[tg] for m in matched if m[tg] is not None]
                if r[tg] is None or len(vals) < min_controls:
                    continue
                mu, sd = statistics.mean(vals), statistics.pstdev(vals) or 1e-9
                ok &= abs(r[tg] - mu) / sd <= BALANCE_Z
            if ok:
                kept.append(r)
        out[cls] = {"interruptions": sum(r["drug_class"] == cls for r in rows), "others_unchanged": len(rs), "balanced": len(kept),
                    "controls": len(cs),
                    "smd_before": {tg: _smd([r[tg] for r in rs], [c[tg] for c in cs]) for tg in (MAP, HR)},
                    "smd_after": {tg: _smd([r[tg] for r in kept], [c[tg] for c in cs]) for tg in (MAP, HR)},
                    "duration_minutes": _q([r["duration"] for r in rs])}
    return out


def aggregate(per_stay: list[dict], *, charting_recorded: bool = True) -> dict:
    hours = sum(p["hours"] for p in per_stay) or 1e-9
    d1 = {"stays": len(per_stay), "stay_hours": round(hours, 1),
          "measurements_per_hour": {t: round(sum(p["measurements"][t] for p in per_stay) / hours, 3) for t in TARGET_ORDER},
          "measurement_times_per_hour": round(sum(p["measurement_times"] for p in per_stay) / hours, 3),
          "measurements_per_hour_median_stay": {t: round(statistics.median([p["measurements"][t] / max(p["hours"], 1e-9) for p in per_stay]), 3)
                                                for t in TARGET_ORDER} if per_stay else {},
          "decisions_per_hour": round(sum(p["decisions"] for p in per_stay) / hours, 4),
          "decisions_per_hour_median_stay": round(statistics.median([p["decisions"] / max(p["hours"], 1e-9) for p in per_stay]), 4) if per_stay else None,
          "decision_gap_minutes": _q([g for p in per_stay for g in p["decision_gaps"]])}
    d2c = defaultdict(Counter)
    for p in per_stay:
        for cls, c in p["d2"].items():
            d2c[cls].update(c)
            d2c["all"].update(c)
    d2 = {cls: {"members": c["members"], **{f"{k}_{w}": round(c[f"{k}_{w}"] / c["members"], 4) if c["members"] else None
                                            for k in ("measured", "charted") for w in WINDOWS}} for cls, c in d2c.items()}
    out = {"d1_density": d1, "d2_measured_before_decision": d2}
    if charting_recorded:
        delays = {t: [x for p in per_stay for x in p["delays"][t]] for t in TARGET_ORDER}
        d4o = defaultdict(Counter)
        for p in per_stay:
            for t, c in p["d4_origins"].items():
                d4o[t].update(c)
        out["d4_charting_delay"] = {
            t: {"measurements": len(v), "share_delayed": round(sum(x > 0 for x in v) / len(v), 4) if v else None,
                "share_delayed_gt_15min": round(sum(x > 15 for x in v) / len(v), 4) if v else None,
                "share_delayed_gt_60min": round(sum(x > 60 for x in v) / len(v), 4) if v else None,
                "delay_minutes_all": _q(v), "delay_minutes_delayed": _q([x for x in v if x > 0]),
                "time_origins": d4o[t]["origins"],
                "newest_not_charted_at_origin": round(d4o[t]["not_charted"] / d4o[t]["origins"], 4) if d4o[t]["origins"] else None,
                "newest_charted_older_by_minutes": _q([g for p in per_stay for g in p["d4_gaps"].get(t, [])])}
            for t, v in delays.items()}
    else:
        out["d4_charting_delay"] = "not available (no charting time in this database)"
    rows = [r for p in per_stay for r in p["d5_interruptions"]]
    controls = [c for p in per_stay for c in p["d5_controls"]]
    by_class = balance(rows, controls)
    out["d5_interruptions"] = {"interruptions": len(rows), "others_unchanged": sum(r["others_unchanged"] for r in rows),
                               "balanced": sum(v["balanced"] for v in by_class.values()), "per_stay_hour": round(len(rows) / hours, 4),
                               "by_class": by_class}
    return out


def run(dataset_root: Path, *, work_root: Path | None = None, split: str = "test", max_stays: int | None = None, progress=print) -> dict:
    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    config = BuildConfig.from_manifest(manifest["config"])
    if work_root:
        store = Path(work_root) / "canonical.sqlite"
    else:
        store = Path(manifest["canonical_store"]["path"])
        if not store.is_file():                                    # the manifest records the build machine's absolute path
            store = Path("data/pipeline") / config.source / f"build_{config.dataset_id}" / "canonical.sqlite"
    if not store.is_file():
        raise FileNotFoundError(f"{store} not found (the builder's canonical timeline; pass --work-root)")
    con = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    t0, per_stay = time.time(), []
    stays = [json.loads(p) for (p,) in con.execute("SELECT payload FROM stays ORDER BY stay_key")]
    stays = [s for s in stays if config.split(s["patient_key"]) == split][:max_stays]
    for n, stay in enumerate(stays, 1):
        events = [json.loads(p) for (p,) in con.execute("SELECT payload FROM events WHERE stay_key=? ORDER BY t,id", (stay["stay_key"],))]
        per_stay.append(stay_properties(stay, events, config))
        if n % 1000 == 0:
            progress(f"{n}/{len(stays)} stays ({time.time() - t0:.0f} s)")
    con.close()
    result = aggregate(per_stay, charting_recorded=config.source != "sicdb")
    return {"schema_version": "rxphys_dataset_properties_1.0", "dataset_id": config.dataset_id, "split": split,
            "canonical_store": str(store), "seconds": round(time.time() - t0, 1), **result}


__all__ = ["aggregate", "balance", "relevant_targets", "run", "stay_properties"]
