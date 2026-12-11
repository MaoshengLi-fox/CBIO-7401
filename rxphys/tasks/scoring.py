"""Scoring primitives shared by the T1 / T2 / T3 evaluators (and the samplers that must match them).

* **Quantile forecasts.**  Weighted interval score (the 80 % interval + median), pinball losses, the quantile CDF
  (piecewise linear through (q10, 0.1), (q50, 0.5), (q90, 0.9) with density-matched exponential tails), its inverse,
  and the CRPS of that CDF.  The same CDF defines the clinical-event probabilities and the T3 samplers, so a quantile
  forecast and S paths drawn from it score alike.
* **Sample forecasts.**  The fair (S-unbiased) sample CRPS.
* **Probabilities.**  Smoothing toward Persist (``mix``), AUROC / AUPRC / ECE.
* **Calibration.**  Split-conformal widening of the 80 % interval (CQR, two-fold cross-fit over stays).
* **Aggregation.**  Stay-equal means (observation → origin → stay → mean over stays) and the per-target physiology
  summary with skills against a baseline on the same rows.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from rxphys.contract.jab import TARGET_ORDER

SMOOTHING_EPSILON = 0.01
BASE_FLOOR = 1e-3                  # Persist probabilities are floored here before mixing
CQR_ALPHA = 0.2                    # the 80 % interval
CQR_MIN_CELL = 30                  # calibration rows per (target, lead bin) before falling back to the target
CQR_MIN_TARGET = 10
CRPS_LEVELS = (np.arange(49) + 0.5) / 49
EVENT_WINDOWS: tuple[tuple[str, float, float], ...] = (("0.5-2h", 0.5, 2.0), ("2-6h", 2.0, 6.0))
EVENTS: tuple[tuple[str, str, str, float], ...] = (
    ("hypotension_map_lt65", "blood_pressure.mean", "<", 65.0),
    ("hypertension_sbp_gt180", "blood_pressure.systolic", ">", 180.0),
    ("tachycardia_hr_gt120", "heart_rate", ">", 120.0),
    ("bradycardia_hr_lt50", "heart_rate", "<", 50.0),
    ("desaturation_spo2_lt90", "oxygen_saturation", "<", 90.0),
    ("tachypnea_rr_gt30", "respiratory_rate", ">", 30.0),
    ("fever_temp_gt38_3", "body_temperature", ">", 38.3),
    ("hypoglycemia_lt70", "blood_glucose", "<", 70.0),
    ("hyperglycemia_gt180", "blood_glucose", ">", 180.0),
)


# ----------------------------------------------------------------------------- quantile forecasts
def interval_score_80(y: float, q10: float, q90: float) -> float:
    result = q90 - q10
    if y < q10:
        result += 10.0 * (q10 - y)
    if y > q90:
        result += 10.0 * (y - q90)
    return result


def weighted_interval_score(y: float, q10: float, q50: float, q90: float) -> float:
    return (0.5 * abs(y - q50) + 0.1 * interval_score_80(y, q10, q90)) / 1.5


def pinball_loss(y: float, q: float, tau: float) -> float:
    residual = y - q
    return max(tau * residual, (tau - 1.0) * residual)


def quantile_cdf(x: float, q10: float, q50: float, q90: float) -> float:
    """P(Y ≤ x) under the piecewise-linear CDF through the three quantiles with density-matched exponential tails."""
    tiny = 1e-9
    if x <= q10:
        b = (q50 - q10) / 4.0                       # density 0.4 / (q50 − q10) at q10 ⇒ tail scale (q50 − q10) / 4
        if b <= tiny:
            return 0.1 if x >= q10 else 0.0
        return 0.1 * math.exp((x - q10) / b)
    if x <= q50:
        return 0.5 if q50 - q10 <= tiny else 0.1 + 0.4 * (x - q10) / (q50 - q10)
    if x <= q90:
        return 0.9 if q90 - q50 <= tiny else 0.5 + 0.4 * (x - q50) / (q90 - q50)
    b = (q90 - q50) / 4.0
    if b <= tiny:
        return 1.0
    return 1.0 - 0.1 * math.exp(-(x - q90) / b)


def inverse_quantile_cdf(u, q10: float, q50: float, q90: float):
    """Inverse of :func:`quantile_cdf`; ``u`` may be a scalar or an array."""
    u = np.clip(np.asarray(u, float), 1e-6, 1 - 1e-6)
    bl, bu = (q50 - q10) / 4.0, (q90 - q50) / 4.0
    lo = q10 + (bl * np.log(u / 0.1) if bl > 1e-9 else 0.0)
    mid1 = q10 + (u - 0.1) / 0.4 * (q50 - q10)
    mid2 = q50 + (u - 0.5) / 0.4 * (q90 - q50)
    hi = q90 - (bu * np.log((1 - u) / 0.1) if bu > 1e-9 else 0.0)
    out = np.where(u < 0.1, lo, np.where(u <= 0.5, mid1, np.where(u <= 0.9, mid2, hi)))
    return float(out) if out.ndim == 0 else out


def crps_quantiles(y: float, q10: float, q50: float, q90: float) -> float:
    """CRPS of the quantile CDF = 2 ∫ pinball_u(y, F⁻¹(u)) du (midpoint rule on 49 levels)."""
    x = inverse_quantile_cdf(CRPS_LEVELS, q10, q50, q90)
    r = y - x
    return float(2 * np.mean(np.maximum(CRPS_LEVELS * r, (CRPS_LEVELS - 1) * r)))


def fair_crps_samples(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fair sample CRPS per column: E|X − y| − Σ_{i≠j}|X_i − X_j| / (2 S (S − 1)); X [S, n], y [n]."""
    S = X.shape[0]
    Xs = np.sort(X, axis=0)
    w = (2 * np.arange(1, S + 1) - S - 1)[:, None]
    pair_sum = 2 * (w * Xs).sum(axis=0)                     # Σ_i Σ_j |X_i − X_j|
    spread = pair_sum / (2 * S * (S - 1)) if S > 1 else 0.0
    return np.abs(X - y).mean(axis=0) - spread


# ----------------------------------------------------------------------------- probabilities
def mix(p: float, base: float | None, eps: float = SMOOTHING_EPSILON) -> float | None:
    """(1 − ε) p + ε max(base, BASE_FLOOR); None without a baseline probability."""
    if base is None:
        return None
    p = min(max(float(p), 0.0), 1.0)
    return (1.0 - eps) * p + eps * min(max(float(base), BASE_FLOOR), 1.0)


def auroc(y, p) -> float | None:
    y, p = np.asarray(y, float), np.asarray(p, float)
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auprc(y, p) -> float | None:
    """Average precision (step-wise, ties broken by input order)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.sum() == 0:
        return None
    y = y[np.argsort(-p, kind="mergesort")]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def ece(y, p, bins: int = 10) -> float | None:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return None
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


# ----------------------------------------------------------------------------- aggregation
def _mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def stay_equal_mean(rows: Sequence[dict], metric: str, *, anchor_key="sample_id", stay_key="stay_key") -> float | None:
    """mean over stays of (mean over origins of (mean over rows))."""
    by_origin: dict[str, list] = defaultdict(list)
    origin_stay: dict[str, str] = {}
    for r in rows:
        if r.get(metric) is None:
            continue
        by_origin[r[anchor_key]].append(r[metric])
        origin_stay[r[anchor_key]] = r[stay_key]
    by_stay: dict[str, list] = defaultdict(list)
    for a, vals in by_origin.items():
        by_stay[origin_stay[a]].append(sum(vals) / len(vals))
    return _mean(sum(v) / len(v) for v in by_stay.values())


PHYSIOLOGY_METRICS = ("wis", "absolute_error", "interval_covered", "interval_width", "pinball_q10", "pinball_q50", "pinball_q90",
                      "signed_error", "crps", "wis_cqr", "covered_cqr", "width_cqr")


def aggregate_physiology(rows: Sequence[dict], baseline: Sequence[dict] | None = None) -> dict[str, Any]:
    """Per-target stay-equal means and skills (1 − score / baseline) for WIS, MAE, CRPS and CQR WIS; macro means over the
    targets that have observations; per lead-time bin WIS and coverage.  ``baseline`` rows must cover the same origins."""
    per_target, base_by_target = {}, defaultdict(list)
    for r in baseline or ():
        base_by_target[r["target_id"]].append(r)
    for target in TARGET_ORDER:
        sub = [r for r in rows if r["target_id"] == target]
        if not sub:
            per_target[target] = {"observations": 0}
            continue
        entry = {"observations": len(sub), "origins": len({r["sample_id"] for r in sub}), "stays": len({r["stay_key"] for r in sub})}
        for metric in PHYSIOLOGY_METRICS:
            entry[metric] = stay_equal_mean(sub, metric)
        entry["coverage_80"], entry["coverage_80_cqr"] = entry.pop("interval_covered"), entry.pop("covered_cqr")
        entry["mae"], entry["bias"] = entry.pop("absolute_error"), entry.pop("signed_error")
        base = base_by_target.get(target)
        if base:
            for metric, name in (("wis", "wis"), ("absolute_error", "mae"), ("crps", "crps"), ("wis_cqr", "wis_cqr")):
                b = stay_equal_mean(base, metric)
                entry[f"baseline_{name}"] = b
                entry[f"{name}_skill"] = (1.0 - entry[name] / b) if b and entry.get(name) is not None else None
        per_target[target] = entry
    scored = [t for t in TARGET_ORDER if per_target[t].get("observations")]

    def macro(key):
        vals = [per_target[t].get(key) for t in scored]
        return _mean(vals) if vals and all(v is not None for v in vals) else None
    summary = {"targets_scored": len(scored), "all_targets_present": len(scored) == len(TARGET_ORDER)}
    for key in ("wis", "mae", "crps", "coverage_80", "interval_width", "wis_cqr", "coverage_80_cqr", "width_cqr"):
        summary[f"physiology_macro_{key}"] = macro(key)
    for key in ("wis_skill", "mae_skill", "crps_skill", "wis_cqr_skill"):
        summary[f"physiology_macro_{key}"] = macro(key) if baseline is not None else None
    lead = {}
    for name in sorted({r["lead_time_bin"] for r in rows}):
        sub = [r for r in rows if r["lead_time_bin"] == name]
        lead[name] = {"observations": len(sub), "wis": stay_equal_mean(sub, "wis"), "coverage_80": stay_equal_mean(sub, "interval_covered")}
    return {"summary": summary, "per_target": per_target, "by_lead_time": lead}


# ----------------------------------------------------------------------------- CQR
def stay_fold(stay_key: str) -> int:
    return int(hashlib.md5(stay_key.encode("utf-8")).hexdigest()[:8], 16) % 2


def _conformal_margin(scores: list[float]) -> float:
    n = len(scores)
    k = min(max(math.ceil((n + 1) * (1.0 - CQR_ALPHA)) - 1, 0), n - 1)
    return sorted(scores)[k]


def apply_cqr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Adds ``wis_cqr``, ``covered_cqr``, ``width_cqr``, ``cqr_margin`` to every measurement row (in place).

    Margins are estimated on the other stay fold, per (target, lead bin); cells with < CQR_MIN_CELL calibration rows use
    the target's rows, targets with < CQR_MIN_TARGET a zero margin.  The median is never moved."""
    cells: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    targets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in rows:
        s = max(r["q10"] - r["value"], r["value"] - r["q90"])
        f = stay_fold(r["stay_key"])
        cells[(r["target_id"], r["lead_time_bin"], f)].append(s)
        targets[(r["target_id"], f)].append(s)
    margins: dict[str, float] = {}

    def margin(target: str, lead: str, fold: int) -> float:
        key = f"{target}|{lead}|{fold}"
        if key not in margins:
            cal = cells.get((target, lead, 1 - fold), [])
            if len(cal) < CQR_MIN_CELL:
                cal = targets.get((target, 1 - fold), [])
            margins[key] = _conformal_margin(cal) if len(cal) >= CQR_MIN_TARGET else 0.0
        return margins[key]

    for r in rows:
        e = margin(r["target_id"], r["lead_time_bin"], stay_fold(r["stay_key"]))
        q10, q90 = min(r["q10"] - e, r["q50"]), max(r["q90"] + e, r["q50"])
        r["cqr_margin"] = e
        r["wis_cqr"] = weighted_interval_score(r["value"], q10, r["q50"], q90)
        r["covered_cqr"] = int(q10 <= r["value"] <= q90)
        r["width_cqr"] = q90 - q10
    return {"alpha": CQR_ALPHA, "folds": 2, "margins": margins}


# ----------------------------------------------------------------------------- clinical events
def event_probability(forecast: dict[str, Any], op: str, threshold: float, lo: float, hi: float) -> float | None:
    """P(the target crosses ``threshold`` within (lo, hi]) — the maximum over the knots in the window."""
    probs = []
    for k in forecast["knots"]:
        t = float(k["lead_time_hours"])
        if lo < t <= hi + 1e-8:
            f = quantile_cdf(threshold, k["q10"], k["q50"], k["q90"])
            probs.append(f if op == "<" else 1.0 - f)
    return max(probs) if probs else None


def event_rows(sample_id: str, stay_key: str, measurements: dict[str, list[tuple[float, float]]], forecasts: dict[str, Any]) -> list[dict]:
    """One row per event × window with a measurement in the window (gold = any measured value crossing the threshold)."""
    rows = []
    for name, target, op, thr in EVENTS:
        obs = measurements.get(target) or []
        for window, lo, hi in EVENT_WINDOWS:
            vals = [y for t, y in obs if lo < t <= hi + 1e-8]
            if not vals or target not in forecasts:
                continue
            p = event_probability(forecasts[target], op, thr, lo, hi)
            if p is None:
                continue
            gold = int(any((y < thr) if op == "<" else (y > thr) for y in vals))
            rows.append({"sample_id": sample_id, "stay_key": stay_key, "event": name, "window": window, "gold": gold, "probability": p,
                         "brier": (p - gold) ** 2})
    return rows


def aggregate_events(rows: Sequence[dict], baseline: Sequence[dict] | None = None, *, min_positives: int = 5) -> dict[str, Any]:
    """Per event × window: prevalence, AUROC, AUPRC, stay-equal Brier, ECE, Brier skill vs the baseline; macro read-outs
    average the cells with ≥ ``min_positives`` positives and negatives."""
    if not rows:
        return {"status": "not_scored"}
    base_by = defaultdict(list)
    for r in baseline or ():
        base_by[(r["event"], r["window"])].append(r)
    cells = {}
    for event, window in sorted({(r["event"], r["window"]) for r in rows}):
        sub = [r for r in rows if r["event"] == event and r["window"] == window]
        labels, probs = [r["gold"] for r in sub], [r["probability"] for r in sub]
        pos = sum(labels)
        entry = {"origins": len(sub), "positives": pos, "prevalence": pos / len(sub), "auroc": auroc(labels, probs),
                 "auprc": auprc(labels, probs), "brier": stay_equal_mean(sub, "brier"), "ece_10": ece(labels, probs),
                 "mean_probability": sum(probs) / len(probs), "scored_in_macro": int(pos >= min_positives and len(sub) - pos >= min_positives)}
        base = base_by.get((event, window))
        if base:
            ids = {r["sample_id"] for r in sub}
            base = [r for r in base if r["sample_id"] in ids]
            bb = stay_equal_mean(base, "brier")
            entry["baseline_auroc"] = auroc([r["gold"] for r in base], [r["probability"] for r in base])
            entry["baseline_brier"] = bb
            entry["brier_skill"] = (1.0 - entry["brier"] / bb) if bb else None
        cells[f"{event}@{window}"] = entry
    macro = [c for c in cells.values() if c["scored_in_macro"]]

    def m(key):
        vals = [c.get(key) for c in macro if c.get(key) is not None]
        return sum(vals) / len(vals) if vals else None
    return {"status": "computed", "cells": cells, "macro_cells": len(macro), "event_macro_auroc": m("auroc"), "event_macro_auprc": m("auprc"),
            "event_macro_brier_skill": m("brier_skill"), "baseline_event_macro_auroc": m("baseline_auroc"),
            "hypotension_auroc": (cells.get("hypotension_map_lt65@0.5-2h") or {}).get("auroc")}


__all__ = ["BASE_FLOOR", "CQR_ALPHA", "EVENTS", "EVENT_WINDOWS", "SMOOTHING_EPSILON", "aggregate_events", "aggregate_physiology", "apply_cqr",
           "auprc", "auroc", "crps_quantiles", "ece", "event_probability", "event_rows", "fair_crps_samples", "interval_score_80",
           "inverse_quantile_cdf", "mix", "pinball_loss", "quantile_cdf", "stay_equal_mean", "stay_fold", "weighted_interval_score"]
