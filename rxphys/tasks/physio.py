"""Physiology scoring shared by the T2 / T3 evaluators.

Forecast block (the T2 prediction, the T3 direct column; a T3 rollout is reduced to it by empirical quantiles)::

    {"<target>": {"median": [10], "lower_interval_width": [10], "upper_interval_width": [10]}, … 8 targets}

on the knots {0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6} h; q10 = median − lower, q90 = median + upper.  A gold observation at
lead t ∈ (0, horizon_end] is scored against the linearly interpolated quantiles (so the causal-mask leak window of a
stepwise model is at most one knot gap).  Observations after an ICU exit do not exist (the label horizon ends there).

Read-outs: per-target stay-equal WIS / MAE / 80 % coverage / width / CRPS and skills vs Persist on the same origins,
their macro means, the CQR-calibrated WIS skill, per lead-time bin, and the nine clinical events in 0.5–2 h / 2–6 h.
A stay-cluster bootstrap gives CIs for the macro skills, and :func:`paired` compares two prediction sets on the same
origins (T2 action-blind / full-future, T3 − T2, rollout − direct).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from rxphys.contract.jab import PREDICTION_GRID_HOURS, TARGET_ORDER
from rxphys.tasks.scoring import (aggregate_events, aggregate_physiology, apply_cqr, crps_quantiles, event_rows, interval_score_80,
                                  pinball_loss, weighted_interval_score)

GRID = tuple(float(h) for h in PREDICTION_GRID_HOURS)
N_KNOTS = len(GRID)
LEAD_BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 6.0))
LEAD_BIN_NAMES = tuple(f"({a:g},{b:g}]" for a, b in LEAD_BINS)
QUANTILE_LEVELS = (0.1, 0.5, 0.9)


class PhysioError(ValueError):
    pass


def lead_bin(t: float) -> str:
    for (a, b), name in zip(LEAD_BINS, LEAD_BIN_NAMES):
        if a < t <= b + 1e-8:
            return name
    return LEAD_BIN_NAMES[0] if t <= 0 else LEAD_BIN_NAMES[-1]


# ----------------------------------------------------------------------------- forecast block
def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_block(block: Any) -> None:
    if not isinstance(block, dict) or set(block) != set(TARGET_ORDER):
        raise PhysioError(f"physiology must have exactly the {len(TARGET_ORDER)} targets")
    for t in TARGET_ORDER:
        b = block[t]
        if not isinstance(b, dict) or set(b) != {"median", "lower_interval_width", "upper_interval_width"}:
            raise PhysioError(f"{t}: needs median, lower_interval_width, upper_interval_width")
        for k in b:
            v = b[k]
            if not isinstance(v, list) or len(v) != N_KNOTS or not all(_finite(x) for x in v):
                raise PhysioError(f"{t}.{k}: {N_KNOTS} finite numbers")
            if k != "median" and any(x < 0 for x in v):
                raise PhysioError(f"{t}.{k}: widths must be ≥ 0")


def canonical_block(block: dict[str, Any]) -> dict[str, Any]:
    """→ {target: {"knots": [{lead_time_hours, q10, q50, q90}]}} (the layout extras.event_rows reads)."""
    out = {}
    for t in TARGET_ORDER:
        b = block[t]
        out[t] = {"knots": [{"lead_time_hours": GRID[i], "q10": b["median"][i] - b["lower_interval_width"][i], "q50": b["median"][i],
                             "q90": b["median"][i] + b["upper_interval_width"][i]} for i in range(N_KNOTS)]}
    return out


def block_from_quantiles(q: dict[str, np.ndarray]) -> dict[str, Any]:
    """{target: array[10, 3] of (q10, q50, q90)} → forecast block (monotone-fixed)."""
    out = {}
    for t in TARGET_ORDER:
        a = np.sort(np.asarray(q[t], float), axis=1)
        out[t] = {"median": a[:, 1].tolist(), "lower_interval_width": (a[:, 1] - a[:, 0]).tolist(),
                  "upper_interval_width": (a[:, 2] - a[:, 1]).tolist()}
    return out


def interpolate(fc: dict[str, Any], t: float) -> tuple[float, float, float]:
    knots = fc["knots"]
    if t <= GRID[0]:
        k = knots[0]
        return k["q10"], k["q50"], k["q90"]
    for a, b in zip(knots, knots[1:]):
        if a["lead_time_hours"] < t <= b["lead_time_hours"] + 1e-9:
            f = (t - a["lead_time_hours"]) / (b["lead_time_hours"] - a["lead_time_hours"])
            return tuple(a[k] + f * (b[k] - a[k]) for k in ("q10", "q50", "q90"))
    k = knots[-1]
    return k["q10"], k["q50"], k["q90"]


# ----------------------------------------------------------------------------- gold and rows
def gold_measurements(label: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    return {g["target_id"]: [(float(o["lead_time_hours"]), float(o["value"])) for o in g["observations"]] for g in label["future_measurements"]}


def measurement_rows(sample_id: str, stay_key: str, gold: dict[str, list], fc: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for target, obs in gold.items():
        for t, y in obs:
            q10, q50, q90 = interpolate(fc[target], t)
            rows.append({"sample_id": sample_id, "stay_key": stay_key, "target_id": target, "lead_time_hours": t, "lead_time_bin": lead_bin(t),
                         "value": y, "q10": q10, "q50": q50, "q90": q90, "wis": weighted_interval_score(y, q10, q50, q90),
                         "interval_score_80": interval_score_80(y, q10, q90), "pinball_q10": pinball_loss(y, q10, 0.1),
                         "pinball_q50": pinball_loss(y, q50, 0.5), "pinball_q90": pinball_loss(y, q90, 0.9), "absolute_error": abs(y - q50),
                         "signed_error": q50 - y, "interval_covered": int(q10 <= y <= q90), "interval_width": q90 - q10,
                         "crps": crps_quantiles(y, q10, q50, q90)})
    return rows


def origin_wis(rows: Iterable[dict], metric: str = "wis") -> dict[tuple[str, str], float]:
    """(sample_id, target) → mean ``metric`` (WIS by default) of that origin's observations of that target."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["sample_id"], r["target_id"])].append(float(r[metric]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ----------------------------------------------------------------------------- aggregation
def summarise(rows: list[dict], base_rows: list[dict] | None, gold_by_id: dict[str, dict], forecasts: dict[str, dict],
              base_forecasts: dict[str, dict] | None, stays: dict[str, str]) -> dict[str, Any]:
    ids = {r["sample_id"] for r in rows}
    base = [r for r in base_rows if r["sample_id"] in ids] if base_rows is not None else None
    cqr = apply_cqr(rows)
    if base is not None:
        apply_cqr(base)
    phys = aggregate_physiology(rows, base)
    ev = [e for sid in ids for e in event_rows(sid, stays[sid], gold_by_id[sid], forecasts[sid])]
    base_ev = ([e for sid in ids if sid in base_forecasts for e in event_rows(sid, stays[sid], gold_by_id[sid], base_forecasts[sid])]
               if base_forecasts else None)
    events = aggregate_events(ev, base_ev)
    return {"physiology": phys, "events": {k: v for k, v in events.items()}, "cqr": {"alpha": cqr["alpha"], "folds": cqr["folds"]}}


def origin_table(rows: Iterable[dict]) -> dict[tuple[str, str], tuple[float, float]]:
    """(sample_id, target) → (mean WIS, mean 80 % coverage) of that origin's observations."""
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        a = acc[(r["sample_id"], r["target_id"])]
        a[0] += r["wis"]
        a[1] += r["interval_covered"]
        a[2] += 1
    return {k: (w / n, c / n) for k, (w, c, n) in acc.items()}


def macro_on(ids: set[str], model: dict, base: dict | None, stay_of: dict[str, str]) -> dict[str, Any]:
    """Stay-equal per-target means on the origins ``ids`` → macro WIS, macro coverage and macro WIS skill (fast strata)."""
    per_t = defaultdict(lambda: defaultdict(lambda: [[], [], []]))
    for (sid, t), (w, c) in model.items():
        if sid in ids:
            cell = per_t[t][stay_of[sid]]
            cell[0].append(w)
            cell[1].append(c)
            if base is not None and (sid, t) in base:
                cell[2].append(base[(sid, t)][0])
    wis, cov, skill = [], [], []
    for t, st in per_t.items():
        mw = float(np.mean([np.mean(v[0]) for v in st.values()]))
        wis.append(mw)
        cov.append(float(np.mean([np.mean(v[1]) for v in st.values()])))
        bv = [np.mean(v[2]) for v in st.values() if v[2]]
        if base is not None and len(bv) == len(st) and np.mean(bv) > 0:
            skill.append(1 - mw / float(np.mean(bv)))
    return {"physiology_macro_wis": float(np.mean(wis)) if wis else None, "physiology_macro_coverage_80": float(np.mean(cov)) if cov else None,
            "physiology_macro_wis_skill": float(np.mean(skill)) if base is not None and skill and len(skill) == len(wis) else None}


def bootstrap_skills(rows: list[dict], base_rows: list[dict], replicates: int = 500, seed: int = 20260930,
                     cluster_of: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stay-cluster percentile CIs of the per-target and macro WIS skill (stay-equal means, as the point estimate).
    ``cluster_of`` (sample_id → cluster, e.g. the eICU hospital; S1-h) resamples those clusters instead of stays — the stay-equal
    point estimate is unchanged, only the resampling unit."""
    if not base_rows or replicates <= 0:
        return {}
    ids = {r["sample_id"] for r in rows}
    m, b = origin_wis(rows), origin_wis(r for r in base_rows if r["sample_id"] in ids)
    stay_of = {r["sample_id"]: r["stay_key"] for r in rows}
    if cluster_of:
        stay_of = {sid: cluster_of.get(sid, st) for sid, st in stay_of.items()}
    stays = sorted(set(stay_of.values()))
    si = {s: i for i, s in enumerate(stays)}
    T = len(TARGET_ORDER)
    num_m, num_b, cnt = np.zeros((len(stays), T)), np.zeros((len(stays), T)), np.zeros((len(stays), T))
    per = defaultdict(lambda: [[], []])
    for (sid, t), v in m.items():
        if (sid, t) in b:
            per[(stay_of[sid], t)][0].append(v)
            per[(stay_of[sid], t)][1].append(b[(sid, t)])
    for (s, t), (vm, vb) in per.items():
        j = TARGET_ORDER.index(t)
        num_m[si[s], j], num_b[si[s], j], cnt[si[s], j] = np.mean(vm), np.mean(vb), 1
    rng = np.random.default_rng(seed)
    out = defaultdict(list)
    for _ in range(replicates):
        w = np.bincount(rng.integers(0, len(stays), len(stays)), minlength=len(stays)).astype(float)[:, None] * cnt
        with np.errstate(invalid="ignore", divide="ignore"):
            mm = (w * num_m).sum(0) / w.sum(0)
            bb = (w * num_b).sum(0) / w.sum(0)
            sk = 1 - mm / bb
        for j, t in enumerate(TARGET_ORDER):
            if np.isfinite(sk[j]):
                out[t].append(sk[j])
        if np.isfinite(sk).all():
            out["macro"].append(float(sk.mean()))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items() if v}


def _stay_matrices(a: dict, b: dict, keys: list, stay_of: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per stay × target: mean over the stay's origins of the origin-mean WIS of A and of B, and a presence mask."""
    stays = sorted({stay_of[s] for s, _ in keys})
    si = {s: i for i, s in enumerate(stays)}
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    for sid, t in keys:
        c = acc[(si[stay_of[sid]], TARGET_ORDER.index(t))]
        c[0] += a[(sid, t)]
        c[1] += b[(sid, t)]
        c[2] += 1
    A, B, M = (np.zeros((len(stays), len(TARGET_ORDER))) for _ in range(3))
    for (i, j), (x, y, n) in acc.items():
        A[i, j], B[i, j], M[i, j] = x / n, y / n, 1
    return A, B, M


def _macro_gain(W: np.ndarray, A, B, M) -> np.ndarray:
    """W [R, stays] weights → R macro relative gains 1 − WIS_A / WIS_B (stay-equal, averaged over present targets)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        den = W @ M
        ga = 1 - (W @ (A * M)) / (W @ (B * M))
        ga[den == 0] = np.nan
    return np.nanmean(ga, axis=1)


def paired(rows_a: list[dict], rows_b: list[dict], strata: dict[str, dict[str, Any]] | None = None, replicates: int = 500,
           seed: int = 20260930, metric: str = "wis") -> dict[str, Any]:
    """A vs B on the origins both scored: relative WIS gain 1 − WIS_A / WIS_B (per target stay-equal means, macro over
    targets), its stay-cluster CI, the share of origins where A is better, and the same per level of each axis in
    ``strata`` ({sample_id: {axis: level}}).  Use ``metric="crps"`` whenever a rollout is involved: its empirical
    quantiles carry Monte-Carlo noise that WIS charges, the fair sample CRPS does not."""
    a, b = origin_wis(rows_a, metric), origin_wis(rows_b, metric)
    keys = sorted(set(a) & set(b))
    stay_of = {r["sample_id"]: r["stay_key"] for r in rows_a}
    rng = np.random.default_rng(seed)

    def block(sel):
        if not sel:
            return None
        A, B, M = _stay_matrices(a, b, sel, stay_of)
        n = A.shape[0]
        point = float(_macro_gain(np.ones((1, n)), A, B, M)[0])
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(replicates)]).astype(float) if replicates else None
        boots = _macro_gain(W, A, B, M) if W is not None else np.array([])
        boots = boots[np.isfinite(boots)]
        per_origin = defaultdict(list)
        for sid, t in sel:
            per_origin[sid].append(a[(sid, t)] / max(b[(sid, t)], 1e-9))
        return {"metric": metric, "origins": len(per_origin), "stays": n, "relative_gain": point,
                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) else None,
                "share_origins_a_better": float(np.mean([np.mean(v) < 1 for v in per_origin.values()]))}

    out = {"overall": block(keys)}
    if strata:
        for axis in sorted({ax for v in strata.values() for ax in v}):
            levels = defaultdict(list)
            for k in keys:
                levels[str(strata.get(k[0], {}).get(axis))].append(k)
            out[axis] = {lvl: block(ks) for lvl, ks in sorted(levels.items())}
    return out


def read_jsonl(path) -> Iterable[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


__all__ = ["GRID", "LEAD_BINS", "LEAD_BIN_NAMES", "N_KNOTS", "PhysioError", "QUANTILE_LEVELS", "block_from_quantiles", "bootstrap_skills",
           "canonical_block", "gold_measurements", "interpolate", "lead_bin", "macro_on", "measurement_rows", "origin_table", "origin_wis",
           "paired", "read_jsonl", "summarise", "validate_block"]
