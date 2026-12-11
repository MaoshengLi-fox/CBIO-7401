"""T2 — physiology given the realised future decisions, revealed step by step (the environment model p(s | h, a)).

Prediction record (JSONL, one per origin, or per substitution variant)::

    {"sample_id": …, "prediction_schema_version": "rxtraj_jabctf_t2_7.0", "task": "T2", "model_id": …,
     "setting": "causal" | "action_blind" | "full_future" | "dose" | "co",
     "prediction": {"physiology": {<8 targets> × {median, lower_interval_width, upper_interval_width} on the 10 knots}}}

``setting`` is what the run was given: ``causal`` = the main protocol (decisions ≤ τ only), ``action_blind`` = no
future decisions (angle C), ``full_future`` = all decisions at once (angle D, the TFT-multi convention), ``dose`` /
``co`` = the T2-dose / T2-co conditions.  The evaluator scores every setting the same way; the angles come from
comparing two runs.

Sub-commands::

    evaluate      A (accuracy: WIS / MAE / coverage / CQR skills vs Persist, per target and lead bin, strata, CIs)
                  and B (the nine clinical events)
    sensitivity   S5: the substitution read-outs over a grid of thresholds (response SD × onset-lag scale × support)
    compare       paired relative gain (WIS, or CRPS when a rollout is involved) of run A over run B, overall / per stratum
                  (C: model vs its action-blind version; D: causal vs full-future; T3 − T2; rollout vs direct)
    substitution  E: paired original / variant predictions on t2_substitution.jsonl — response, direction against the
                  pharmacological table, placebo (irrelevant-target) response and anticipation (change before the edit);
                 R7 onset jump (|Δ| at the first knot that sees the action when it precedes the drug's onset — a change
                 there is the action rewriting the current-state estimate, not an effect) and R8 the expected cells
                 split into titration-target cells (indication opposes the effect) and off-titration cells

Persist (the skill denominator, it never reads an action) is written by ``rxphys.models.baselines``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rxphys.contract.drug_classes import expected_sign, is_titration_target, onset_hours
from rxphys.contract.jab import TARGET_ORDER
from rxphys.tasks import physio as P

T2_SCHEMA = "rxtraj_jabctf_t2_7.0"
EVAL_SCHEMA = "rxtraj_jabctf_t2_evaluation_7.0"
SETTINGS = ("causal", "action_blind", "full_future", "dose", "co")
STRATA = ("future_decisions_bin", "next_drug_class", "running_group", "activity_bin", "stay_density_bin", "map_stratum",
          "glucose_recency_bin", "origin_type", "ventilated")
RESPONSE_SD = 0.1
RESPONSE_WINDOW_H = 2.0


class T2ContractError(ValueError):
    pass


def validate_t2_record(rec: dict[str, Any]) -> None:
    if not isinstance(rec, dict) or rec.get("prediction_schema_version") != T2_SCHEMA or rec.get("task") != "T2":
        raise T2ContractError("not a T2 prediction record")
    if not isinstance(rec.get("sample_id"), str) or not rec.get("model_id"):
        raise T2ContractError("sample_id and model_id are required")
    if rec.get("setting") not in SETTINGS:
        raise T2ContractError(f"setting must be one of {SETTINGS}")
    p = rec.get("prediction")
    if not isinstance(p, dict) or set(p) != {"physiology"}:
        raise T2ContractError("prediction must be {physiology}")
    try:
        P.validate_block(p["physiology"])
    except P.PhysioError as exc:
        raise T2ContractError(str(exc)) from exc


def load_predictions(path, validate=validate_t2_record, block=lambda r: r["prediction"]["physiology"]) -> tuple[dict, Counter, Counter]:
    out, issues, meta = {}, Counter(), Counter()
    for rec in P.read_jsonl(path):
        try:
            validate(rec)
        except ValueError as exc:
            issues["contract_invalid:" + str(exc)[:60]] += 1
            continue
        if rec["sample_id"] in out:
            issues["duplicate"] += 1
            continue
        out[rec["sample_id"]] = P.canonical_block(block(rec))
        meta[f"{rec['model_id']}|{rec.get('setting', rec.get('mode'))}"] += 1
    return out, issues, meta


def load_gold(subset_dir: Path) -> tuple[dict, dict, dict]:
    selection = json.loads((Path(subset_dir) / "selection.manifest.json").read_text(encoding="utf-8"))
    gold, tags, stays = {}, {}, {}
    for r in P.read_jsonl(Path(subset_dir) / "private_labels.jsonl"):
        sid = r["sample_id"]
        gold[sid] = P.gold_measurements(r["label"])
        tags[sid] = {k: r["task_tags"].get(k) for k in STRATA}
        tags[sid]["n_future_decisions"] = len(r["label"]["future_decisions"])
        tags[sid]["hospital"] = r["task_tags"].get("hospital")          # eICU: the hospital-cluster bootstrap (S1-h)
        stays[sid] = selection["stays"].get(sid, sid)
    return gold, tags, stays


def score(gold: dict, stays: dict, forecasts: dict) -> list[dict]:
    return [row for sid, fc in forecasts.items() if sid in gold for row in P.measurement_rows(sid, stays[sid], gold[sid], fc)]


def _headline(summary: dict) -> dict[str, Any]:
    s, ev = summary["physiology"]["summary"], summary["events"]
    return {k: s.get(k) for k in ("physiology_macro_wis", "physiology_macro_wis_skill", "physiology_macro_crps", "physiology_macro_crps_skill",
                                  "physiology_macro_mae_skill",
                                  "physiology_macro_wis_cqr_skill", "physiology_macro_coverage_80", "physiology_macro_coverage_80_cqr",
                                  "physiology_macro_interval_width")} | \
           {k: ev.get(k) for k in ("event_macro_auroc", "event_macro_brier_skill", "baseline_event_macro_auroc", "hypotension_auroc")}


def evaluate_forecasts(*, gold, tags, stays, forecasts, base_forecasts, bootstrap_replicates, output_dir, extra_meta,
                       row_hook=None) -> dict[str, Any]:
    """``row_hook(rows)`` may rewrite measurement rows in place before aggregation (T3: the sample CRPS of rollouts)."""
    rows = score(gold, stays, forecasts)
    if row_hook is not None:
        row_hook(rows)
    base_rows = score(gold, stays, base_forecasts) if base_forecasts else None
    summary = P.summarise(rows, base_rows, gold, forecasts, base_forecasts, stays)
    ci = P.bootstrap_skills(rows, base_rows or [], bootstrap_replicates)
    # S1-h: multi-centre sources (eICU) also get CIs that resample hospitals, the unit the stays are nested in
    hospitals = {sid: t["hospital"] for sid, t in tags.items() if t.get("hospital")}
    ci_h = P.bootstrap_skills(rows, base_rows or [], bootstrap_replicates, cluster_of=hospitals) if len(set(hospitals.values())) > 1 else {}
    strata = {}
    m_tab = P.origin_table(rows)
    b_tab = P.origin_table(base_rows) if base_rows else None
    for axis in STRATA + ("n_future_decisions",):
        levels = defaultdict(set)
        for sid in forecasts:
            if sid in tags:
                levels[str(tags[sid].get(axis))].add(sid)
        strata[axis] = {lvl: {"origins": len(ids), **P.macro_on(ids, m_tab, b_tab, stays)} for lvl, ids in sorted(levels.items())}
    missing = len(set(gold) - set(forecasts))
    metrics = {**extra_meta, "coverage": {"gold": len(gold), "scored": len(set(forecasts) & set(gold)), "missing": missing,
                                          "complete": missing == 0 and not extra_meta.get("issues")},
               "headline": _headline(summary), "ci95": ci, **({"ci95_hospital": ci_h, "hospitals": len(set(hospitals.values()))} if ci_h else {}),
               "physiology": summary["physiology"], "events": summary["events"], "strata": strata}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n", encoding="utf-8")
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return metrics


def evaluate(*, subset_dir, predictions, output_dir, baseline=None, bootstrap_replicates=500) -> dict[str, Any]:
    gold, tags, stays = load_gold(subset_dir)
    fc, issues, meta = load_predictions(predictions)
    base = load_predictions(baseline)[0] if baseline else None
    extra = {"schema_version": EVAL_SCHEMA, "task": "T2", "subset": str(subset_dir), "predictions": str(predictions),
             "predictions_sha256": hashlib.sha256(Path(predictions).read_bytes()).hexdigest(), "baseline": str(baseline) if baseline else None,
             "runs": dict(meta), "issues": dict(issues)}
    return evaluate_forecasts(gold=gold, tags=tags, stays=stays, forecasts={k: v for k, v in fc.items() if k in gold}, base_forecasts=base,
                              bootstrap_replicates=bootstrap_replicates, output_dir=output_dir, extra_meta=extra)


def read_rows(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(*, subset_dir, rows_a, rows_b, output=None, replicates=500, metric="wis") -> dict[str, Any]:
    """Paired comparison of two evaluated runs (their rows.csv) on the same origins (``metric`` = wis | crps)."""
    _, tags, _ = load_gold(subset_dir)
    out = {"a": str(rows_a), "b": str(rows_b), "metric": metric,
           "comparison": P.paired(read_rows(rows_a), read_rows(rows_b), tags, replicates, metric=metric)}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- substitution (angle E)
def _gold_sd(subset_dir) -> dict[str, float]:
    vals = defaultdict(list)
    for r in P.read_jsonl(Path(subset_dir) / "private_labels.jsonl"):
        for g in r["label"]["future_measurements"]:
            vals[g["target_id"]].extend(o["value"] for o in g["observations"])
    return {t: float(np.std(v)) if len(v) > 1 else 1.0 for t, v in vals.items()}


def expected_delta(edit: dict, target: str) -> int:
    return int(np.sign(sum(expected_sign(c, a, target) for c, a in edit["added"]) - sum(expected_sign(c, a, target) for c, a in edit["removed"])))


def edit_classes(edit: dict) -> list[str]:
    return [c for c, _ in edit["added"]] + [c for c, _ in edit["removed"]]


def onset_of(edit: dict, target: str) -> float | None:
    """Earliest pharmacological onset on ``target`` among the edit's members with an expectation there (R7)."""
    lags = [onset_hours(c, target) for c in edit_classes(edit)]
    lags = [x for x in lags if x is not None]
    return min(lags) if lags else None


def titration_of(edit: dict, target: str) -> bool:
    """Whether ``target`` is the titration variable of any member of the edit (R8: indication-conflict cell)."""
    return any(is_titration_target(c, target) for c in edit_classes(edit))


def support_of(edit: dict, propensity: dict[str, float]) -> float | None:
    """P(a decision with each added (class, action) within 6 h | history) at the origin; the smallest over the added
    members.  None for edits that add nothing (delete, shift); 0 for an added member that is infeasible there."""
    added = [f"{c}|{a}" for c, a in edit["added"]]
    if not added:
        return None
    return min(propensity.get(k, 0.0) for k in added)


def _names_at(decisions: list[dict] | None, t: float) -> set[str]:
    return {str(m.get("medication", "")).casefold() for d in decisions or [] if abs(float(d["time_hours"]) - t) < 1e-6 for m in d.get("members", [])}


def _edited_drugs(v: dict, base: dict[str, list[dict]] | None, origin: dict[str, set[str]] | None) -> set[str]:
    """Drug names involved in a variant's edit (S7): the members of the edited decision before and after the edit — from the
    variant's own future decisions, the base conditions (the drug a deletion removed), the edit's members (θ_init) and the
    origin decision (θ_init deletions)."""
    e = v["edit"]
    names = _names_at(v.get("future_decisions"), e["time_hours"]) | _names_at(v.get("future_decisions"), e.get("shifted_to_hours", -1.0))
    names |= {str(m.get("medication", "")).casefold() for m in e.get("members") or []}
    if base is not None:
        names |= _names_at(base.get(v["base_sample_id"]), e["time_hours"])
    if origin is not None:
        names |= origin.get(v["base_sample_id"], set())
    return {n for n in names if n}


def _origin_drugs(subset_dir: Path) -> dict[str, set[str]]:
    """sample_id → casefolded names of the decision taken at the origin (for the θ_init variants)."""
    from rxphys.models.features import medication_name
    from rxphys.models.init import origin_decision
    out = {}
    for r in P.read_jsonl(Path(subset_dir) / "input.jsonl"):
        out[r["sample_id"]] = {medication_name(row["item"]).casefold() for row in origin_decision(r["input"])}
    return out


def _direction(cs: list[dict]) -> dict:
    n, r = sum(c["n"] for c in cs), sum(c["responses"] for c in cs)
    agree, dis = sum(c["agree"] for c in cs), sum(c["disagree"] for c in cs)
    return {"comparisons": n, "response_rate": r / n if n else None, "net_direction": (agree - dis) / r if r else None}


def _onset_stats(xs: list[float], response_sd: float = RESPONSE_SD) -> dict:
    return {"n": len(xs), "mean_abs_sd": float(np.mean(xs)) if xs else None,
            "share_gt_0.1sd": float(np.mean(np.array(xs) > response_sd)) if xs else None}


def _stay_bootstrap(per_stay: dict, replicates: int, seed: int = 20260930) -> dict:
    """R11 (review round 4, 5.2 W3 / Opus W15): percentile bootstrap over stays of the titration response rate, its net direction
    and the placebo rate per edit kind, and of the margin response − placebo (is the pass on SICdb, 5–6 % vs 1–2 %, more than
    noise?)."""
    rng = np.random.default_rng(seed)
    stays = sorted(per_stay)
    kinds = sorted({k for s in stays for k in per_stay[s]})
    keys = ("tit_n", "tit_resp", "tit_agree", "pla_n", "pla_resp")
    M = {k: np.array([[per_stay[s][k].get(x, 0) for x in keys] for s in stays], dtype=float) for k in kinds}
    def rates(A):
        tn, tr, ta, pn, pr = A.sum(axis=0)
        resp = tr / tn if tn else np.nan
        pla = pr / pn if pn else np.nan
        return resp, (2 * ta - tr) / tr if tr else np.nan, pla, resp - pla
    out = {}
    for k in kinds:
        point = rates(M[k])
        draws = np.array([rates(M[k][idx]) for idx in (rng.integers(0, len(stays), len(stays)) for _ in range(replicates))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a kind without placebo or titration cells: all-NaN column
            ci = np.nanpercentile(draws, [2.5, 97.5], axis=0)
        out[k] = {name: {"point": None if np.isnan(p) else float(p), "ci95": [None if np.isnan(x) else float(x) for x in ci[:, i]]}
                  for i, (name, p) in enumerate(zip(("titration_response_rate", "titration_net_direction", "placebo_response_rate", "margin"), point))}
    return {"stays": len(stays), "replicates": replicates, "by_kind": out}


def _magnitude(xs: list[float]) -> dict:
    """R10 (review round 4): the titration comparisons without any threshold — net direction weighted by |Δ|, and the
    distribution of the signed change (SD units; + = with pharmacology), so a model is not scored only by whether it
    crosses 0.1 SD."""
    if not xs:
        return {"n": 0}
    x = np.array(xs)
    return {"n": len(xs), "weighted_net_direction": float(x.sum() / np.abs(x).sum()) if np.abs(x).sum() else None,
            "mean_signed_sd": float(x.mean()), "abs_q50": float(np.median(np.abs(x))), "abs_q90": float(np.quantile(np.abs(x), 0.9)),
            "share_abs_gt_0.05": float(np.mean(np.abs(x) > 0.05)), "share_abs_gt_0.1": float(np.mean(np.abs(x) > 0.1)),
            "share_abs_gt_0.2": float(np.mean(np.abs(x) > 0.2))}


def _by_kind(cells: dict, antic: dict, onset: dict | None = None, response_sd: float = RESPONSE_SD, mags: dict | None = None) -> dict:
    out = {}
    onset = onset or {}
    mags = mags or {}
    for kind in sorted({k for k, _, _ in cells}):
        exp = [c for (k, lbl, _), c in cells.items() if k == kind and lbl != "placebo"]
        pla = [c for (k, lbl, _), c in cells.items() if k == kind and lbl == "placebo"]
        n_e, r_e = sum(c["n"] for c in exp), sum(c["responses"] for c in exp)
        agree, dis = sum(c["agree"] for c in exp), sum(c["disagree"] for c in exp)
        n_p, r_p = sum(c["n"] for c in pla), sum(c["responses"] for c in pla)
        out[kind] = {"expected_comparisons": n_e, "response_rate": r_e / n_e if n_e else None,
                     "net_direction": (agree - dis) / r_e if r_e else None,
                     "placebo_comparisons": n_p, "placebo_response_rate": r_p / n_p if n_p else None,
                     "anticipation_mean_abs_sd": float(np.mean(antic[kind])) if antic.get(kind) else None,
                     "anticipation_share_gt_0.1sd": float(np.mean(np.array(antic[kind]) > response_sd)) if antic.get(kind) else None,
                     # R8: the expected cells split by whether the target is a titration variable of the edited class
                     "titration": _direction([c for c in exp if c.get("titration")]),
                     "off_titration": _direction([c for c in exp if not c.get("titration")]),
                     # R7: |Δ| at the first knot that sees the action, when that knot precedes the pharmacological onset
                     "onset_jump": _onset_stats(onset.get((kind, "expected"), []), response_sd),
                     "onset_jump_placebo": _onset_stats(onset.get((kind, "placebo"), []), response_sd),
                     # R10: magnitude-weighted direction over all expected cells (Σ sign·Δ / Σ|Δ|, no threshold) and the
                     # signed-change distribution on the titration cells
                     "weighted_net_direction": (sum(c["sum_signed_x1000"] for c in exp) / sum(c["sum_abs_delta_x1000"] for c in exp))
                     if sum(c["sum_abs_delta_x1000"] for c in exp) else None,
                     "titration_magnitude": _magnitude(mags.get(kind, []))}
    return out


def substitution(*, subset_dir, predictions, variants_predictions, output=None, propensity=None, support_threshold=0.05,
                 variants_file: str = "t2_substitution.jsonl", response_sd: float = RESPONSE_SD, onset_scale: float = 1.0,
                 exclude_drugs: list[str] | None = None, bootstrap: int = 0, _loaded: tuple | None = None) -> dict[str, Any]:
    """Original predictions (the causal run on the subset) vs predictions on its t2_substitution.jsonl variants.

    With ``propensity`` (``rxphys positivity predict`` on the same subset), the read-outs are also split by support: a
    variant is *supported* when every decision member it adds has propensity ≥ ``support_threshold`` at the origin,
    *extrapolated* otherwise (R2).  ``response_sd`` (the |Δq50| / SD threshold of a response) and ``onset_scale`` (the
    pharmacological onset lags multiplied; R7 counts a knot only when its lag ≤ scaled onset) are the S5 sensitivity knobs.
    ``exclude_drugs`` (S7, pharmacology-table sensitivity) drops every variant whose edited decision involves a drug whose name
    contains one of the given substrings (e.g. milrinone, dobutamine, ketamine — members whose class-level expected direction
    is wrong for them); the number dropped is reported."""
    orig, var, sd = _loaded or (load_predictions(predictions)[0], load_predictions(variants_predictions)[0], _gold_sd(subset_dir))
    excl = [x.casefold() for x in (exclude_drugs or []) if x]
    base_dec = origin_dec = None
    if excl:
        if variants_file.startswith("init_"):
            origin_dec = _origin_drugs(subset_dir)
        else:
            base_dec = {r["sample_id"]: r["future_decisions"] for r in P.read_jsonl(Path(subset_dir) / "t2_conditions.jsonl")}
    excluded = Counter()
    prop = {r["sample_id"]: r["propensity"] for r in P.read_jsonl(propensity)} if propensity else None
    strata = defaultdict(lambda: defaultdict(Counter))
    antic = defaultdict(lambda: defaultdict(list))
    onset = defaultdict(lambda: defaultdict(list))
    onset_lags = defaultdict(list)
    mags = defaultdict(lambda: defaultdict(list))        # R10: signed Δ / SD of every titration comparison (no threshold)
    per_stay = defaultdict(lambda: defaultdict(Counter))  # R11: stay → kind → counts of the reverse-titration / placebo comparisons
    stay_of = {}
    if bootstrap:
        sel = json.loads((Path(subset_dir) / "selection.manifest.json").read_text(encoding="utf-8")).get("stays", {})
        stay_of = {sid: sel.get(sid, sid) for sid in orig}
    support_counts = Counter()
    for v in P.read_jsonl(Path(subset_dir) / variants_file):
        a, b = orig.get(v["base_sample_id"]), var.get(v["sample_id"])
        if a is None or b is None:
            continue
        if excl and any(x in n for n in _edited_drugs(v, base_dec, origin_dec) for x in excl):
            excluded[v["kind"]] += 1
            continue
        e = v["edit"]
        names = ["all"]
        if prop is not None:
            sup = support_of(e, prop.get(v["base_sample_id"], {}))
            stratum = "not_applicable" if sup is None else "supported" if sup >= support_threshold else "extrapolated"
            names.append(stratum)
            support_counts[(v["kind"], stratum)] += 1
        t0 = e["time_hours"]
        t1 = e.get("shifted_to_hours", t0 + RESPONSE_WINDOW_H)
        label = "+".join(f"{c}:{x}" for c, x in e["removed"]) + "→" + "+".join(f"{c}:{x}" for c, x in e["added"])
        first = next((i for i, h in enumerate(P.GRID) if h >= t0 - 1e-6), None)   # first knot that sees the action
        for t in TARGET_ORDER:
            ka, kb = a[t]["knots"], b[t]["knots"]
            pre = [(kb[i]["q50"] - ka[i]["q50"]) / sd.get(t, 1.0) for i, h in enumerate(P.GRID) if h < t0 - 1e-6]
            post = [(kb[i]["q50"] - ka[i]["q50"]) / sd.get(t, 1.0) for i, h in enumerate(P.GRID) if t0 < h <= t1 + 1e-6]
            exp = expected_delta(e, t)
            for name in names:
                if pre:
                    antic[name][v["kind"]].append(float(np.mean(np.abs(pre))))
            if first is not None:
                lag = P.GRID[first] - t0
                ons = onset_of(e, t) if exp else RESPONSE_WINDOW_H     # a placebo target has no onset: any jump counts
                if ons is not None and lag <= ons * (onset_scale if exp else 1.0) + 1e-6:
                    jump = abs(kb[first]["q50"] - ka[first]["q50"]) / sd.get(t, 1.0)
                    for name in names:
                        onset[name][(v["kind"], "expected" if exp else "placebo")].append(float(jump))
                    if exp:
                        onset_lags[v["kind"]].append(float(lag))
            if not post:
                continue
            d = float(np.mean(post))
            if bootstrap:
                ps = per_stay[stay_of.get(v["base_sample_id"], v["base_sample_id"])][v["kind"]]
                if exp and titration_of(e, t):
                    ps["tit_n"] += 1
                    ps["tit_resp"] += int(abs(d) > response_sd)
                    ps["tit_agree"] += int(abs(d) > response_sd and np.sign(d) == exp)
                elif not exp:
                    ps["pla_n"] += 1
                    ps["pla_resp"] += int(abs(d) > response_sd)
            for name in names:
                c = strata[name][(v["kind"], label if exp else "placebo", t)]
                c["n"] += 1
                c["expected_sign"] = exp
                c["titration"] = int(bool(exp) and titration_of(e, t))
                if abs(d) > response_sd:
                    c["responses"] += 1
                    if exp:
                        c["agree" if np.sign(d) == exp else "disagree"] += 1
                c["sum_abs_delta_x1000"] += int(1000 * abs(d))
                if exp:
                    c["sum_signed_x1000"] += int(1000 * exp * d)        # + = with pharmacology, weighted by magnitude
                    if c["titration"]:
                        mags[name][v["kind"]].append(float(exp * d))
    cells = strata["all"]
    table = [{"kind": k, "edit": lbl, "target": t, "n": c["n"], "expected_sign": c["expected_sign"], "titration": bool(c.get("titration")),
              "response_rate": c["responses"] / c["n"], "net_direction": (c["agree"] - c["disagree"]) / c["responses"] if c["responses"] else None,
              "mean_abs_delta_sd": c["sum_abs_delta_x1000"] / 1000 / c["n"]}
             for (k, lbl, t), c in sorted(cells.items()) if c["n"] >= 5]
    out = {"schema_version": EVAL_SCHEMA + "+substitution", "predictions": str(predictions), "variants": str(variants_predictions), "variants_file": variants_file,
           "response_threshold_sd": response_sd, "onset_scale": onset_scale, "by_kind": _by_kind(cells, antic["all"], onset["all"], response_sd, mags["all"]), "cells": table,
           "onset_lag_hours": {k: {"n": len(v), "median": float(np.median(v)), "max": float(max(v))} for k, v in onset_lags.items()}}
    if excl:
        out["exclude_drugs"] = {"names": excl, "variants_excluded": dict(excluded)}
    if bootstrap:
        out["ci95_stay"] = _stay_bootstrap(per_stay, bootstrap)
    if prop is not None:
        out["support"] = {"propensity": str(propensity), "threshold": support_threshold,
                          "variants": {f"{k}|{s}": n for (k, s), n in sorted(support_counts.items())},
                          "by_kind": {s: _by_kind(strata[s], antic[s], onset[s], response_sd, mags[s]) for s in ("supported", "extrapolated") if s in strata}}
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return out


RESPONSE_GRID = (0.05, 0.1, 0.2)
SUPPORT_GRID = (0.02, 0.05, 0.1)
ONSET_GRID = (0.5, 1.0, 1.5)


def _summary(d: dict) -> dict:
    """The headline read-outs of one substitution result: per kind response / net direction, pooled titration vs off-titration
    direction, pooled onset-jump share, and the supported / extrapolated direction when present."""
    k = d["by_kind"]

    def pooled(cells, key):
        n = sum((cells.get(x) or {}).get(key, {}).get("comparisons", 0) for x in cells)
        resp = sum(((cells.get(x) or {}).get(key, {}).get("response_rate") or 0) * (cells.get(x) or {}).get(key, {}).get("comparisons", 0) for x in cells)
        net = sum(((cells.get(x) or {}).get(key, {}).get("net_direction") or 0) * ((cells.get(x) or {}).get(key, {}).get("response_rate") or 0)
                  * (cells.get(x) or {}).get(key, {}).get("comparisons", 0) for x in cells)
        return {"n": n, "response_rate": resp / n if n else None, "net_direction": net / resp if resp else None}

    oj = [(v["onset_jump"]["n"], v["onset_jump"]["share_gt_0.1sd"]) for v in k.values() if v.get("onset_jump", {}).get("n")]
    out = {"by_kind": {x: {"response_rate": v["response_rate"], "net_direction": v["net_direction"], "placebo_response_rate": v["placebo_response_rate"]}
                       for x, v in k.items()},
           "titration": pooled(k, "titration"), "off_titration": pooled(k, "off_titration"),
           "onset_jump_share": sum(n * s for n, s in oj) / sum(n for n, _ in oj) if oj else None}
    if "support" in d:
        out["support"] = {s: {x: {"response_rate": v["response_rate"], "net_direction": v["net_direction"]} for x, v in cells.items()}
                          for s, cells in d["support"]["by_kind"].items()}
    return out


def sensitivity(*, subset_dir, predictions, variants_predictions, output, propensity=None, variants_file="t2_substitution.jsonl",
                response_grid=RESPONSE_GRID, support_grid=SUPPORT_GRID, onset_grid=ONSET_GRID) -> dict[str, Any]:
    """S5: the substitution read-outs over a grid of thresholds — response |Δ| / SD, support propensity, onset-lag scale —
    from the same predictions (no model is rerun); the default grid is the paper's."""
    loaded = (load_predictions(predictions)[0], load_predictions(variants_predictions)[0], _gold_sd(subset_dir))
    grid = []
    for r in response_grid:
        for o in onset_grid:
            for s in (support_grid if propensity else (0.05,)):
                d = substitution(subset_dir=subset_dir, predictions=predictions, variants_predictions=variants_predictions, propensity=propensity,
                                 support_threshold=s, variants_file=variants_file, response_sd=r, onset_scale=o, _loaded=loaded)
                grid.append({"response_sd": r, "onset_scale": o, "support_threshold": s if propensity else None, **_summary(d)})
    out = {"schema_version": EVAL_SCHEMA + "+sensitivity", "predictions": str(predictions), "variants": str(variants_predictions),
           "variants_file": variants_file, "default": {"response_sd": RESPONSE_SD, "onset_scale": 1.0, "support_threshold": 0.05}, "grid": grid}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--subset-dir", required=True, type=Path)
    e.add_argument("--predictions", required=True, type=Path)
    e.add_argument("--output-dir", required=True, type=Path)
    e.add_argument("--baseline", type=Path)
    e.add_argument("--bootstrap", type=int, default=500)
    c = sub.add_parser("compare")
    c.add_argument("--subset-dir", required=True, type=Path)
    c.add_argument("--rows-a", required=True, type=Path)
    c.add_argument("--rows-b", required=True, type=Path)
    c.add_argument("--output", type=Path)
    c.add_argument("--metric", choices=("wis", "crps"), default="wis", help="crps whenever a rollout is involved")
    s = sub.add_parser("substitution")
    s.add_argument("--subset-dir", required=True, type=Path)
    s.add_argument("--predictions", required=True, type=Path)
    s.add_argument("--variants-predictions", required=True, type=Path)
    s.add_argument("--output", type=Path)
    s.add_argument("--propensity", type=Path, help="per-origin propensities (rxphys positivity predict) → split by support (R2)")
    s.add_argument("--support-threshold", type=float, default=0.05)
    s.add_argument("--bootstrap", type=int, default=0, help="R11: stay-bootstrap replicates for the titration response / placebo rates (ci95_stay)")
    s.add_argument("--variants-file", default="t2_substitution.jsonl", help="init_substitution.jsonl for the θ_init column")
    s.add_argument("--response-sd", type=float, default=RESPONSE_SD)
    s.add_argument("--onset-scale", type=float, default=1.0)
    s.add_argument("--exclude-drugs", default="", help="S7: comma-separated drug-name substrings whose edits are dropped (e.g. milrinone,dobutamine,ketamine)")
    z = sub.add_parser("sensitivity", help="S5: the read-outs over the threshold grid (response SD × onset scale × support)")
    z.add_argument("--subset-dir", required=True, type=Path)
    z.add_argument("--predictions", required=True, type=Path)
    z.add_argument("--variants-predictions", required=True, type=Path)
    z.add_argument("--output", required=True, type=Path)
    z.add_argument("--propensity", type=Path)
    z.add_argument("--variants-file", default="t2_substitution.jsonl")
    a = p.parse_args(argv)
    if a.cmd == "evaluate":
        m = evaluate(subset_dir=a.subset_dir, predictions=a.predictions, output_dir=a.output_dir, baseline=a.baseline,
                     bootstrap_replicates=a.bootstrap)
        print(json.dumps({"coverage": m["coverage"], "headline": m["headline"]}, default=float))
    elif a.cmd == "compare":
        print(json.dumps(compare(subset_dir=a.subset_dir, rows_a=a.rows_a, rows_b=a.rows_b, output=a.output, metric=a.metric)["comparison"]["overall"], default=float))
    elif a.cmd == "sensitivity":
        d = sensitivity(subset_dir=a.subset_dir, predictions=a.predictions, variants_predictions=a.variants_predictions, output=a.output,
                        propensity=a.propensity, variants_file=a.variants_file)
        print(json.dumps({"combinations": len(d["grid"]), "output": str(a.output)}))
    else:
        print(json.dumps(substitution(subset_dir=a.subset_dir, predictions=a.predictions, variants_predictions=a.variants_predictions,
                                      output=a.output, propensity=a.propensity, support_threshold=a.support_threshold,
                                      variants_file=a.variants_file, response_sd=a.response_sd, onset_scale=a.onset_scale,
                                      exclude_drugs=[x.strip() for x in a.exclude_drugs.split(",") if x.strip()], bootstrap=a.bootstrap)["by_kind"], default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
