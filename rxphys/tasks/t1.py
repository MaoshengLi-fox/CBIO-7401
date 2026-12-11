"""T1 — the next clinician decision after a time origin: when (8-way timing) and what (drug × action members).

Prediction record (JSONL, one per origin)::

    {"sample_id": …, "prediction_schema_version": "rxtraj_jabctf_t1_7.0", "task": "T1", "model_id": …,
     "prediction": {"timing": {"bins": [6 probabilities for 0–15 / 15–30 / 30–60 min / 1–2 / 2–4 / 4–6 h],
                               "none_within_6h": p, "icu_exit_first": p},                          # the 8 sum to 1
                    "decision": {"candidates": [≤5 × {"probability": p,
                                                       "members": [{"medication": text, "identity"?: id,
                                                                    "action": "start|stop|up|down"}]}],
                                 "unlisted_probability": p}}}                                   # given a decision; sums to 1

Gold (``label.next_decision``): the 8-way timing class (bin 0–5, NONE_WITHIN_HORIZON, ICU_EXIT_FIRST) and, for decisions,
the member signature {(concept_id, action)}.

Read-outs (``evaluate``):

* **timing** — 8-way NLL (raw and smoothed toward Persist, ``scoring.mix``) and Brier, with skills vs Persist; AUROC / AUPRC /
  ECE of "a decision within 1 h" and "within 6 h"; a discrete-time C-index (cumulative decision probability by the end
  of the event bin; ICU exits censor at their time);
* **content** (origins with a decision) — exact R@1/3/5 of the member signature, member F1 of the top candidate, drug-class
  F1 and action-type F1 of the top candidate, R@1 macro-averaged over the gold drug class;
* **clinical** — initiation / weaning read-outs: P(next decision within 1 h / 6 h contains a start of class c) for
  origins not on c, P(it contains a stop or down of class c) for origins on c, as AUROC / AUPRC;
* **strata** — every read-out recomputed per activity_bin, running_group, since_last_decision_bin, origin_type;
* stay-cluster bootstrap CIs for the headline numbers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rxphys.contract.drug_classes import classify
from rxphys.contract.jab import DECISION_ACTIONS, DECISION_TIME_BINS_MINUTES
from rxphys.contract.resolver import identity_of, load_frozen_medication_resolver
from rxphys.tasks.scoring import auprc, auroc, ece, mix

T1_SCHEMA = "rxtraj_jabctf_t1_7.0"
EVAL_SCHEMA = "rxtraj_jabctf_t1_evaluation_7.0"
N_BINS = len(DECISION_TIME_BINS_MINUTES)
CLASS_NONE, CLASS_EXIT = N_BINS, N_BINS + 1
N_CLASSES = N_BINS + 2
TIMING_LABELS = tuple(f"{int(a)}-{int(b)}m" for a, b in DECISION_TIME_BINS_MINUTES) + ("none_within_6h", "icu_exit_first")
MAX_CANDIDATES = 5
TOL = 1e-3
CLINICAL_CLASSES = ("vasopressor_inotrope", "sedation_analgesia", "insulin")
STRATA = ("activity_bin", "running_group", "since_last_decision_bin", "origin_type", "stay_density_bin")


class T1ContractError(ValueError):
    pass


# ----------------------------------------------------------------------------- records
def validate_t1_record(record: dict[str, Any]) -> None:
    if not isinstance(record, dict) or record.get("prediction_schema_version") != T1_SCHEMA or record.get("task") != "T1":
        raise T1ContractError("not a T1 prediction record")
    if not isinstance(record.get("sample_id"), str) or not record.get("model_id"):
        raise T1ContractError("sample_id and model_id are required")
    p = record.get("prediction")
    if not isinstance(p, dict) or set(p) != {"timing", "decision"}:
        raise T1ContractError("prediction must have exactly timing and decision")
    t = p["timing"]
    if not isinstance(t, dict) or set(t) != {"bins", "none_within_6h", "icu_exit_first"}:
        raise T1ContractError("timing must have bins, none_within_6h, icu_exit_first")
    probs = list(t["bins"]) + [t["none_within_6h"], t["icu_exit_first"]]
    if len(t["bins"]) != N_BINS or any(not _prob(x) for x in probs) or abs(sum(probs) - 1) > 10 * TOL:
        raise T1ContractError(f"timing must be {N_CLASSES} probabilities summing to 1")
    d = p["decision"]
    if not isinstance(d, dict) or set(d) != {"candidates", "unlisted_probability"}:
        raise T1ContractError("decision must have candidates and unlisted_probability")
    cands = d["candidates"]
    if not isinstance(cands, list) or len(cands) > MAX_CANDIDATES:
        raise T1ContractError(f"at most {MAX_CANDIDATES} candidates")
    total = d["unlisted_probability"] if _prob(d["unlisted_probability"]) else None
    if total is None:
        raise T1ContractError("unlisted_probability must be a probability")
    for c in cands:
        if not isinstance(c, dict) or not _prob(c.get("probability")) or not isinstance(c.get("members"), list) or not c["members"]:
            raise T1ContractError("each candidate needs a probability and ≥1 member")
        total += c["probability"]
        for m in c["members"]:
            if not isinstance(m, dict) or not isinstance(m.get("medication"), str) or m.get("action") not in DECISION_ACTIONS:
                raise T1ContractError(f"member needs medication text and action in {DECISION_ACTIONS}")
    if abs(total - 1) > 10 * TOL:
        raise T1ContractError("decision probabilities must sum to 1")


def _prob(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and -1e-9 <= x <= 1 + 1e-9


def canonical(record: dict[str, Any], resolver) -> dict[str, Any]:
    """→ {"timing": np.array(8) normalised, "candidates": [(signature, p, [member dicts])], "unlisted": p}."""
    p = record["prediction"]
    t = np.clip(np.array(list(p["timing"]["bins"]) + [p["timing"]["none_within_6h"], p["timing"]["icu_exit_first"]], float), 0, 1)
    t = t / t.sum() if t.sum() > 0 else np.full(N_CLASSES, 1 / N_CLASSES)
    merged: dict[tuple, float] = defaultdict(float)
    names: dict[tuple, list] = {}
    for c in p["decision"]["candidates"]:
        members = []
        for m in c["members"]:
            ident = m.get("identity") or identity_of(resolver, m["medication"])[0]
            members.append({"identity": ident, "medication": m["medication"], "action": m["action"]})
        sig = tuple(sorted({(m["identity"], m["action"]) for m in members}))
        merged[sig] += float(c["probability"])
        names.setdefault(sig, members)
    total = sum(merged.values()) + float(p["decision"]["unlisted_probability"])
    scale = 1 / total if total > 0 else 1.0
    cands = sorted(((s, v * scale, names[s]) for s, v in merged.items()), key=lambda x: -x[1])
    return {"timing": t, "candidates": cands, "unlisted": float(p["decision"]["unlisted_probability"]) * scale}


def gold_of(label_record: dict[str, Any]) -> dict[str, Any]:
    L = label_record["label"]
    nd = L["next_decision"]
    cls = nd["time_bin"] if nd["status"] == "DECISION" else CLASS_NONE if nd["status"] == "NONE_WITHIN_HORIZON" else CLASS_EXIT
    exit_h = L["terminal"]["time_hours"]
    members = nd["members"]
    return {"sample_id": label_record["sample_id"], "class": cls, "exit_hours": exit_h,
            "signature": tuple(sorted({(m["concept_id"], m["action"]) for m in members})),
            "classes": sorted({m["drug_class"] for m in members}), "actions": sorted({m["action"] for m in members}),
            "members": members, "tags": label_record["task_tags"]}


# ----------------------------------------------------------------------------- per-origin rows
def _f1(a: set, b: set) -> float:
    tp = len(a & b)
    if not a and not b:
        return 1.0
    p = tp / len(b) if b else 0.0
    r = tp / len(a) if a else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def clinical_prob(c: dict[str, Any], drug_class: str, actions: tuple[str, ...], within_bins: int, classify_member) -> float:
    """P(next decision within the first ``within_bins`` timing bins contains a member of ``drug_class`` with one of ``actions``)."""
    p_time = float(c["timing"][:within_bins].sum())
    p_content = sum(p for _, p, members in c["candidates"]
                    if any(m["action"] in actions and classify_member(m) == drug_class for m in members))
    return p_time * p_content


def score_rows(gold: dict[str, dict], preds: dict[str, dict], base: dict[str, dict] | None, classify_member) -> list[dict]:
    rows = []
    for sid, g in gold.items():
        c = preds.get(sid)
        if c is None:
            continue
        t = c["timing"]
        k = g["class"]
        row = {"sample_id": sid, "stay_key": g["tags"].get("_stay"), "gold_class": k,
               "timing_nll": -math.log(max(t[k], 1e-15)), "timing_brier": float(((t - np.eye(N_CLASSES)[k]) ** 2).sum()),
               "p_within_1h": float(t[:3].sum()), "p_within_6h": float(t[:N_BINS].sum()),
               "gold_within_1h": int(k < 3), "gold_within_6h": int(k < N_BINS)}
        if base is not None and sid in base:
            row["timing_nll_smoothed"] = -math.log(mix(t[k], base[sid]["timing"][k]))
            row["base_timing_nll"] = -math.log(max(base[sid]["timing"][k], 1e-15))
            row["base_timing_brier"] = float(((base[sid]["timing"] - np.eye(N_CLASSES)[k]) ** 2).sum())
        row["cumulative"] = np.cumsum(t[:N_BINS]).tolist()
        if k < N_BINS:
            sigs = [s for s, _, _ in c["candidates"]]
            rank = next((i + 1 for i, s in enumerate(sigs) if s == g["signature"]), None)
            top = c["candidates"][0][2] if c["candidates"] else []
            row.update({"content_scored": 1, "hit_rank": rank,
                        **{f"r_at_{j}": int(rank is not None and rank <= j) for j in (1, 3, 5)},
                        "member_f1": _f1(set(g["signature"]), {(m["identity"], m["action"]) for m in top}),
                        "class_f1": _f1(set(g["classes"]), {classify_member(m) for m in top}),
                        "action_f1": _f1(set(g["actions"]), {m["action"] for m in top}),
                        "gold_primary_class": g["classes"][0] if len(g["classes"]) == 1 else "mixed",
                        "gold_probability": next((p for s, p, _ in c["candidates"] if s == g["signature"]), 0.0)})
        else:
            row["content_scored"] = 0
        running = set(g["tags"].get("running_classes") or [])
        for cls in CLINICAL_CLASSES:
            short = cls.split("_")[0]
            gold_start_6 = int(k < N_BINS and any(m["drug_class"] == cls and m["action"] == "start" for m in g["members"]))
            gold_off_6 = int(k < N_BINS and any(m["drug_class"] == cls and m["action"] in ("stop", "down") for m in g["members"]))
            if cls not in running:
                row[f"clin_{short}_start_6h_p"] = clinical_prob(c, cls, ("start",), N_BINS, classify_member)
                row[f"clin_{short}_start_6h_y"] = gold_start_6
                row[f"clin_{short}_start_1h_p"] = clinical_prob(c, cls, ("start",), 3, classify_member)
                row[f"clin_{short}_start_1h_y"] = int(gold_start_6 and k < 3)
            else:
                row[f"clin_{short}_wean_6h_p"] = clinical_prob(c, cls, ("stop", "down"), N_BINS, classify_member)
                row[f"clin_{short}_wean_6h_y"] = gold_off_6
        for axis in STRATA:
            row["tag:" + axis] = g["tags"].get(axis)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- statistics
def c_index(rows) -> float | None:
    """Discrete-time concordance: an origin whose decision falls in bin b should carry a higher cumulative decision
    probability by the end of bin b than every origin still decision-free (and in the ICU) at that time."""
    bins_end_h = [b / 60 for _, b in DECISION_TIME_BINS_MINUTES]
    cum = np.array([r["cumulative"] for r in rows])
    cls = np.array([r["gold_class"] for r in rows])
    exit_h = np.array([r.get("_exit_hours") if r.get("_exit_hours") is not None else np.inf for r in rows], float)
    conc = ties = total = 0.0
    for b in range(N_BINS):
        events = np.where(cls == b)[0]
        if not len(events):
            continue
        at_risk = np.where(((cls > b) & (cls < N_BINS)) | (cls == CLASS_NONE) | ((cls == CLASS_EXIT) & (exit_h > bins_end_h[b])))[0]
        if not len(at_risk):
            continue
        ref = np.sort(cum[at_risk, b])
        for i in events:
            v = cum[i, b]
            lo = np.searchsorted(ref, v, side="left")
            hi = np.searchsorted(ref, v, side="right")
            conc += lo
            ties += hi - lo
            total += len(ref)
    return float((conc + 0.5 * ties) / total) if total else None


def _mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def summarise(rows) -> dict[str, Any]:
    content = [r for r in rows if r["content_scored"]]
    out = {"origins": len(rows), "with_decision": len(content),
           "timing_nll": _mean(rows, "timing_nll"), "timing_nll_smoothed": _mean(rows, "timing_nll_smoothed"),
           "timing_brier": _mean(rows, "timing_brier"),
           "auroc_within_1h": auroc([r["gold_within_1h"] for r in rows], [r["p_within_1h"] for r in rows]),
           "auroc_within_6h": auroc([r["gold_within_6h"] for r in rows], [r["p_within_6h"] for r in rows]),
           "auprc_within_1h": auprc([r["gold_within_1h"] for r in rows], [r["p_within_1h"] for r in rows]),
           "ece_within_6h": ece([r["gold_within_6h"] for r in rows], [r["p_within_6h"] for r in rows]),
           "c_index": c_index(rows)}
    base_nll, base_brier = _mean(rows, "base_timing_nll"), _mean(rows, "base_timing_brier")
    if base_nll:
        out["timing_nll_skill"] = 1 - out["timing_nll"] / base_nll
        out["timing_nll_smoothed_skill"] = 1 - out["timing_nll_smoothed"] / base_nll
        out["timing_brier_skill"] = 1 - out["timing_brier"] / base_brier
    for key in ("r_at_1", "r_at_3", "r_at_5", "member_f1", "class_f1", "action_f1"):
        out[key] = _mean(content, key)
    by_class = defaultdict(list)
    for r in content:
        by_class[r["gold_primary_class"]].append(r["r_at_1"])
    out["r_at_1_by_class"] = {k: {"n": len(v), "r_at_1": float(np.mean(v))} for k, v in sorted(by_class.items())}
    macro = [v["r_at_1"] for k, v in out["r_at_1_by_class"].items() if v["n"] >= 10 and k != "mixed"]
    out["r_at_1_class_macro"] = float(np.mean(macro)) if macro else None
    clinical = {}
    for key in sorted({k[:-2] for r in rows for k in r if k.startswith("clin_") and k.endswith("_p")}):
        sub = [r for r in rows if key + "_p" in r]
        y, p = [r[key + "_y"] for r in sub], [r[key + "_p"] for r in sub]
        clinical[key[5:]] = {"n": len(sub), "positives": int(sum(y)), "auroc": auroc(y, p), "auprc": auprc(y, p)}
    out["clinical"] = clinical
    return out


def bootstrap(rows, replicates=1000, seed=20260930, cluster_of: dict | None = None) -> dict[str, list[float]]:
    """Stay-cluster percentile CIs; ``cluster_of`` (sample_id → cluster, e.g. the eICU hospital; S1-h) resamples those instead."""
    by_stay = defaultdict(list)
    for r in rows:
        by_stay[cluster_of.get(r["sample_id"], r["stay_key"]) if cluster_of else r["stay_key"]].append(r)
    stays = sorted(by_stay)
    rng = np.random.default_rng(seed)
    keys = ("timing_nll_smoothed", "timing_brier", "r_at_1", "member_f1", "auroc_within_6h", "timing_nll_smoothed_skill")
    samples = defaultdict(list)
    for _ in range(replicates):
        draw = [r for i in rng.integers(0, len(stays), len(stays)) for r in by_stay[stays[i]]]
        content = [r for r in draw if r["content_scored"]]
        vals = {"timing_nll_smoothed": _mean(draw, "timing_nll_smoothed"), "timing_brier": _mean(draw, "timing_brier"),
                "r_at_1": _mean(content, "r_at_1"), "member_f1": _mean(content, "member_f1"),
                "auroc_within_6h": auroc([r["gold_within_6h"] for r in draw], [r["p_within_6h"] for r in draw])}
        b = _mean(draw, "base_timing_nll")
        vals["timing_nll_smoothed_skill"] = (1 - vals["timing_nll_smoothed"] / b) if b and vals["timing_nll_smoothed"] is not None else None
        for k in keys:
            if vals.get(k) is not None:
                samples[k].append(vals[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


# ----------------------------------------------------------------------------- evaluator
def member_classifier(dataset_root):
    """member dict → drug class from the ATC codes of its identity (the dataset's drug KB), else its medication name.
    A class the model declares is not used: the read-outs classify every model's members the same way."""
    from rxphys.drugkb.knowledge_base import load_frozen_drug_knowledge_base
    atc = load_frozen_drug_knowledge_base(Path(dataset_root) / "drugkb").evaluation_atc_properties()

    def classify_member(m):
        return classify(m.get("medication"), atc.get(m.get("identity")))
    return classify_member


def _read(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_predictions(path, resolver) -> tuple[dict[str, dict], Counter]:
    out, issues = {}, Counter()
    for rec in _read(path):
        try:
            validate_t1_record(rec)
        except T1ContractError as exc:
            issues["contract_invalid:" + str(exc)[:60]] += 1
            continue
        if rec["sample_id"] in out:
            issues["duplicate"] += 1
            continue
        out[rec["sample_id"]] = canonical(rec, resolver)
    return out, issues


def evaluate(*, subset_dir, predictions, output_dir, baseline=None, bootstrap_replicates=1000) -> dict[str, Any]:
    subset_dir, output_dir = Path(subset_dir), Path(output_dir)
    dataset_root = subset_dir.parent
    resolver = load_frozen_medication_resolver(dataset_root / "drugkb" / "medication_resolver.json")
    classify_member = member_classifier(dataset_root)
    selection = json.loads((subset_dir / "selection.manifest.json").read_text(encoding="utf-8"))
    gold = {}
    for r in _read(subset_dir / "private_labels.jsonl"):
        g = gold_of(r)
        g["tags"] = dict(g["tags"], _stay=selection["stays"].get(r["sample_id"]))
        gold[r["sample_id"]] = g
    preds, issues = load_predictions(predictions, resolver)
    base = load_predictions(baseline, resolver)[0] if baseline else None
    rows = score_rows(gold, preds, base, classify_member)
    for r in rows:
        r["_exit_hours"] = gold[r["sample_id"]]["exit_hours"]
    missing = len(set(gold) - set(preds))
    headline = summarise(rows)
    ci = bootstrap(rows, bootstrap_replicates) if bootstrap_replicates else {}
    hospitals = {sid: g["tags"].get("hospital") for sid, g in gold.items() if g["tags"].get("hospital")}
    ci_h = bootstrap(rows, bootstrap_replicates, cluster_of=hospitals) if bootstrap_replicates and len(set(hospitals.values())) > 1 else {}
    strata = {}
    for axis in STRATA:
        levels = sorted({str(r.get("tag:" + axis)) for r in rows})
        strata[axis] = {lvl: {k: v for k, v in summarise([r for r in rows if str(r.get("tag:" + axis)) == lvl]).items()
                              if k in ("origins", "with_decision", "timing_nll_smoothed", "auroc_within_6h", "r_at_1", "member_f1",
                                       "timing_nll_smoothed_skill")} for lvl in levels}
    models = Counter(json.loads(l).get("model_id") for l in Path(predictions).read_text(encoding="utf-8").splitlines() if l.strip())
    metrics = {"schema_version": EVAL_SCHEMA, "task": "T1", "subset": str(subset_dir), "predictions": str(predictions),
               "predictions_sha256": hashlib.sha256(Path(predictions).read_bytes()).hexdigest(),
               "baseline": str(baseline) if baseline else None, "model_ids": dict(models),
               "coverage": {"gold": len(gold), "scored": len(rows), "missing": missing, "issues": dict(issues),
                            "complete": missing == 0 and not issues},
               "headline": headline, "ci95": ci, **({"ci95_hospital": ci_h, "hospitals": len(set(hospitals.values()))} if ci_h else {}),
               "strata": strata, "timing_labels": list(TIMING_LABELS)}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n", encoding="utf-8")
    keys = sorted({k for r in rows for k in r if k not in ("cumulative",)})
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--subset-dir", required=True, type=Path)
    e.add_argument("--predictions", required=True, type=Path)
    e.add_argument("--output-dir", required=True, type=Path)
    e.add_argument("--baseline", type=Path, help="Persist T1 predictions for the same subset (smoothing + skills)")
    e.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args(argv)
    m = evaluate(subset_dir=a.subset_dir, predictions=a.predictions, output_dir=a.output_dir, baseline=a.baseline,
                 bootstrap_replicates=a.bootstrap)
    print(json.dumps({"coverage": m["coverage"], "headline": {k: v for k, v in m["headline"].items() if not isinstance(v, dict)}}, default=float))
    return 0


__all__ = ["CLASS_EXIT", "CLASS_NONE", "N_CLASSES", "T1_SCHEMA", "TIMING_LABELS", "canonical", "evaluate", "gold_of", "member_classifier",
           "score_rows", "summarise", "validate_t1_record"]


if __name__ == "__main__":
    raise SystemExit(main())
