"""T3 — joint policy × environment rollout p(s_{t:t+6h}, a_{t:t+6h} | h_t), plus the "direct forecast" column.

Prediction record (JSONL, one per origin)::

    {"sample_id": …, "prediction_schema_version": "rxtraj_jabctf_t3_7.0", "task": "T3", "model_id": …,
     "mode": "rollout",
     "prediction": {"trajectories": [S × {"decisions": [{"t_min": 35, "members": [{"medication": …, "identity"?: …,
                                                                                   "drug_class": …, "action": "up"}]}],
                                          "exit_min": null | minutes,
                                          "physiology": {<8 targets>: [10 sampled values on the knots]}}]}}

    {… "mode": "direct", "prediction": {"physiology": <T2 quantile block>}}

A rollout keeps simulating physiology after a simulated ICU exit (all 10 values are required); decisions after the
simulated exit are ignored.  Gold stops at the real exit.

Read-outs (``evaluate``):

* **A physiology** — the rollout's empirical q10 / q50 / q90 per target × knot, scored exactly like T2 (WIS / MAE /
  coverage / CQR skills vs the Persist T2 forecast, events, strata, CIs); the CRPS column of a rollout is the *fair*
  sample CRPS of its S paths (linear between knots), which — unlike WIS on empirical quantiles — carries no
  Monte-Carlo penalty for a small S, so rollouts and quantile forecasts (T2, direct) compare on CRPS;
* **D decision process** (rollouts) — CRPS of the number of decisions before the horizon end (skill vs a reference run
  when given); per lead bin × drug class × action: Brier of "the interval contains such a member" (mean over the 28
  pairs) and AUROC of any decision per bin; start / wean AUROC of the three clinical classes over 6 h; ICU exit Brier
  and AUROC; and the first simulated decision read as a T1 prediction (timing NLL, R@1 / member F1 via rxphys.tasks.t1);
* **E joint events** (rollouts) — P(MAP < 65 followed within 1 h by a vasopressor start / up), P(glucose > 180 followed
  within 2 h by an insulin start / up), P(on a vasopressor, MAP > 75 followed within 2 h by a vasopressor down / stop):
  AUROC, Brier, mean simulated vs observed rate.

B (T3 − T2 of the same model) and C (rollout − direct) are ``python -m rxphys t2 compare --metric crps`` on the two
rows.csv.
F (energy score, rank histograms) and G (error growth per step) are appendix read-outs, not implemented yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rxphys.contract.drug_classes import DRUG_CLASSES
from rxphys.contract.jab import DECISION_ACTIONS, TARGET_ORDER, decision_time_bin
from rxphys.contract.resolver import identity_of, load_frozen_medication_resolver
from rxphys.tasks import physio as P
from rxphys.tasks import t1 as T1
from rxphys.tasks import t2 as T2
from rxphys.tasks.scoring import auprc, auroc, fair_crps_samples

T3_SCHEMA = "rxtraj_jabctf_t3_7.0"
EVAL_SCHEMA = "rxtraj_jabctf_t3_evaluation_7.0"
MODES = ("rollout", "direct")
MAX_TRAJECTORIES = 200
TIMING_ALPHA = 0.5
VASO, INSULIN = "vasopressor_inotrope", "insulin"
JOINT_EVENTS = (  # name, target, op, threshold, class, actions, window h, requires class running at the origin
    ("hypotension_then_vaso_1h", "blood_pressure.mean", "<", 65.0, VASO, ("start", "up"), 1.0, False),
    ("hyperglycemia_then_insulin_2h", "blood_glucose", ">", 180.0, INSULIN, ("start", "up"), 2.0, False),
    ("map_gt75_on_vaso_then_wean_2h", "blood_pressure.mean", ">", 75.0, VASO, ("down", "stop"), 2.0, True),
)


class T3ContractError(ValueError):
    pass


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_t3_record(rec: dict[str, Any]) -> None:
    if not isinstance(rec, dict) or rec.get("prediction_schema_version") != T3_SCHEMA or rec.get("task") != "T3":
        raise T3ContractError("not a T3 prediction record")
    if not isinstance(rec.get("sample_id"), str) or not rec.get("model_id") or rec.get("mode") not in MODES:
        raise T3ContractError("sample_id, model_id and mode ∈ {rollout, direct} are required")
    p = rec.get("prediction")
    if rec["mode"] == "direct":
        if not isinstance(p, dict) or set(p) != {"physiology"}:
            raise T3ContractError("direct prediction must be {physiology}")
        try:
            P.validate_block(p["physiology"])
        except P.PhysioError as exc:
            raise T3ContractError(str(exc)) from exc
        return
    if not isinstance(p, dict) or set(p) != {"trajectories"}:
        raise T3ContractError("rollout prediction must be {trajectories}")
    trajs = p["trajectories"]
    if not isinstance(trajs, list) or not 1 <= len(trajs) <= MAX_TRAJECTORIES:
        raise T3ContractError(f"1–{MAX_TRAJECTORIES} trajectories")
    for tr in trajs:
        if not isinstance(tr, dict) or set(tr) != {"decisions", "exit_min", "physiology"}:
            raise T3ContractError("trajectory needs decisions, exit_min, physiology")
        if tr["exit_min"] is not None and not (_finite(tr["exit_min"]) and tr["exit_min"] >= 0):
            raise T3ContractError("exit_min must be null or ≥ 0")
        ph = tr["physiology"]
        if not isinstance(ph, dict) or set(ph) != set(TARGET_ORDER):
            raise T3ContractError("trajectory physiology must have the 8 targets")
        for t in TARGET_ORDER:
            if not isinstance(ph[t], list) or len(ph[t]) != P.N_KNOTS or not all(_finite(x) for x in ph[t]):
                raise T3ContractError(f"{t}: {P.N_KNOTS} finite sampled values")
        last = -1.0
        for d in tr["decisions"]:
            if not isinstance(d, dict) or not _finite(d.get("t_min")) or not 0 < d["t_min"] <= 360 or d["t_min"] < last:
                raise T3ContractError("decisions need increasing t_min in (0, 360]")
            last = d["t_min"]
            if not isinstance(d.get("members"), list) or not d["members"]:
                raise T3ContractError("a decision needs ≥ 1 member")
            for m in d["members"]:
                if not isinstance(m, dict) or not isinstance(m.get("medication"), str) or m.get("action") not in DECISION_ACTIONS \
                        or m.get("drug_class") not in DRUG_CLASSES:
                    raise T3ContractError("member needs medication, drug_class and action")


# ----------------------------------------------------------------------------- canonical rollouts
def canonical_rollout(rec: dict[str, Any], resolver) -> dict[str, Any]:
    trajs = rec["prediction"]["trajectories"]
    paths = {t: np.array([tr["physiology"][t] for tr in trajs], float) for t in TARGET_ORDER}
    decs, exits = [], []
    for tr in trajs:
        ex = tr["exit_min"]
        exits.append(ex)
        keep = []
        for d in tr["decisions"]:
            if ex is not None and d["t_min"] >= ex:
                break
            keep.append({"t_h": d["t_min"] / 60, "members": [{"identity": m.get("identity") or identity_of(resolver, m["medication"])[0],
                                                               "medication": m["medication"], "drug_class": m["drug_class"],
                                                               "action": m["action"]} for m in d["members"]]})
        decs.append(keep)
    q = {t: np.stack([np.quantile(paths[t], lv, axis=0) for lv in P.QUANTILE_LEVELS], axis=1) for t in TARGET_ORDER}
    return {"paths": paths, "decisions": decs, "exits": exits, "forecast": P.canonical_block(P.block_from_quantiles(q)), "S": len(trajs)}


def load(path, resolver) -> tuple[dict[str, dict], Counter, Counter]:
    out, issues, meta = {}, Counter(), Counter()
    for rec in P.read_jsonl(path):
        try:
            validate_t3_record(rec)
        except T3ContractError as exc:
            issues["contract_invalid:" + str(exc)[:60]] += 1
            continue
        if rec["sample_id"] in out:
            issues["duplicate"] += 1
            continue
        if rec["mode"] == "direct":
            out[rec["sample_id"]] = {"forecast": P.canonical_block(rec["prediction"]["physiology"]), "mode": "direct"}
        else:
            out[rec["sample_id"]] = {**canonical_rollout(rec, resolver), "mode": "rollout"}
        meta[f"{rec['model_id']}|{rec['mode']}"] += 1
    return out, issues, meta


# ----------------------------------------------------------------------------- read-outs
def sample_crps_hook(preds: dict):
    """Row hook: replace the quantile CRPS of rollout rows by the fair sample CRPS of the S paths (interpolated linearly
    between knots at the observation time)."""
    grid = np.array(P.GRID)

    def hook(rows):
        groups = defaultdict(list)
        for r in rows:
            if preds.get(r["sample_id"], {}).get("mode") == "rollout":
                groups[(r["sample_id"], r["target_id"])].append(r)
        for (sid, t), rs in groups.items():
            leads = np.array([r["lead_time_hours"] for r in rs])
            X = np.stack([np.interp(leads, grid, p) for p in preds[sid]["paths"][t]])
            for r, v in zip(rs, fair_crps_samples(X, np.array([r["value"] for r in rs]))):
                r["crps"] = float(v)
    return hook


def _count_crps(samples: list[int], y: int) -> float:
    x = np.asarray(samples, float)
    return float(np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))


def _bin_of(t_h: float) -> int | None:
    for k, (a, b) in enumerate(P.LEAD_BINS):
        if a < t_h <= b + 1e-9:
            return k
    return None


def decision_readouts(labels: dict, stays: dict, preds: dict, classify_member) -> dict[str, Any]:
    count_rows, pair_briers, any_bins, clin, exits, t1_gold, t1_pred = [], [], defaultdict(lambda: ([], [])), defaultdict(lambda: ([], [])), ([], []), {}, {}
    for sid, c in preds.items():
        if c["mode"] != "rollout" or sid not in labels:
            continue
        L, tags = labels[sid]["label"], labels[sid]["task_tags"]
        end = L["horizon_end_hours"]
        gold_decs = L["future_decisions"]
        sim = [[d for d in traj if d["t_h"] <= end + 1e-9] for traj in c["decisions"]]
        count_rows.append({"sample_id": sid, "stay_key": stays[sid], "count_crps": _count_crps([len(s) for s in sim], len(gold_decs)),
                           "gold_count": len(gold_decs), "mean_simulated_count": float(np.mean([len(s) for s in sim]))})
        S = len(sim)
        for k, (a, b) in enumerate(P.LEAD_BINS):
            if a >= end:
                break
            g_pairs = {(m["drug_class"], m["action"]) for d in gold_decs if _bin_of(d["time_hours"]) == k for m in d["members"]}
            s_pairs = [{(m["drug_class"], m["action"]) for d in s if _bin_of(d["t_h"]) == k for m in d["members"]} for s in sim]
            br = [((sum((cl, ac) in sp for sp in s_pairs) / S) - int((cl, ac) in g_pairs)) ** 2 for cl in DRUG_CLASSES for ac in DECISION_ACTIONS]
            pair_briers.append(float(np.mean(br)))
            any_bins[k][0].append(int(bool(g_pairs)))
            any_bins[k][1].append(sum(bool(sp) for sp in s_pairs) / S)
        running = set(tags.get("running_classes") or [])
        for cls in T1.CLINICAL_CLASSES:
            short = cls.split("_")[0]
            kind, acts = ("wean", ("stop", "down")) if cls in running else ("start", ("start",))
            y = int(any(m["drug_class"] == cls and m["action"] in acts for d in gold_decs for m in d["members"]))
            p = sum(any(m["drug_class"] == cls and m["action"] in acts for d in s for m in d["members"]) for s in sim) / S
            clin[f"{short}_{kind}_6h"][0].append(y)
            clin[f"{short}_{kind}_6h"][1].append(p)
        exits[0].append(int(L["terminal"]["event_type"] != "NONE"))
        exits[1].append(sum(e is not None and e / 60 <= 6.0 for e in c["exits"]) / S)
        t1_gold[sid] = T1.gold_of(labels[sid])
        t1_gold[sid]["tags"] = dict(t1_gold[sid]["tags"], _stay=stays[sid])
        t1_pred[sid] = first_decision_as_t1(c)
    t1_rows = T1.score_rows(t1_gold, t1_pred, None, classify_member)
    for r in t1_rows:
        r["_exit_hours"] = t1_gold[r["sample_id"]]["exit_hours"]
    t1s = T1.summarise(t1_rows) if t1_rows else {}
    return {"origins": len(count_rows),
            "count_crps": _stay_mean(count_rows, "count_crps"),
            "mean_simulated_count": float(np.mean([r["mean_simulated_count"] for r in count_rows])) if count_rows else None,
            "mean_gold_count": float(np.mean([r["gold_count"] for r in count_rows])) if count_rows else None,
            "pair_brier": float(np.mean(pair_briers)) if pair_briers else None,
            "any_decision_auroc_by_bin": {P.LEAD_BIN_NAMES[k]: auroc(*v) for k, v in sorted(any_bins.items())},
            "clinical_6h": {k: {"n": len(v[0]), "positives": int(sum(v[0])), "auroc": auroc(*v), "auprc": auprc(*v),
                                "brier": float(np.mean((np.array(v[1]) - np.array(v[0])) ** 2))} for k, v in sorted(clin.items())},
            "icu_exit": {"auroc": auroc(*exits), "brier": float(np.mean((np.array(exits[1]) - np.array(exits[0])) ** 2)) if exits[0] else None,
                         "rate": float(np.mean(exits[0])) if exits[0] else None, "simulated_rate": float(np.mean(exits[1])) if exits[1] else None},
            "first_decision_as_t1": {k: t1s.get(k) for k in ("timing_nll", "timing_brier", "auroc_within_6h", "c_index", "r_at_1", "r_at_5",
                                                              "member_f1", "action_f1")},
            "_count_rows": count_rows}


def first_decision_as_t1(c: dict) -> dict[str, Any]:
    """The rollout's first simulated decision as a T1 canonical prediction (timing counts + signature frequencies)."""
    counts = np.full(T1.N_CLASSES, TIMING_ALPHA)
    sigs, names = Counter(), {}
    for traj, ex in zip(c["decisions"], c["exits"]):
        if traj:
            d = traj[0]
            counts[decision_time_bin(d["t_h"] * 60)] += 1
            sig = tuple(sorted({(m["identity"], m["action"]) for m in d["members"]}))
            sigs[sig] += 1
            names.setdefault(sig, d["members"])
        elif ex is not None and ex <= 360:
            counts[T1.CLASS_EXIT] += 1
        else:
            counts[T1.CLASS_NONE] += 1
    n_dec = sum(sigs.values())
    cands = [(s, v / n_dec, names[s]) for s, v in sigs.most_common(T1.MAX_CANDIDATES)] if n_dec else []
    return {"timing": counts / counts.sum(), "candidates": cands, "unlisted": 1 - sum(p for _, p, _ in cands)}


def _stay_mean(rows, key):
    by = defaultdict(list)
    for r in rows:
        by[r["stay_key"]].append(r[key])
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def joint_events(labels: dict, preds: dict) -> dict[str, Any]:
    out = {}
    grid = P.GRID
    for name, target, op, thr, cls, acts, window, need_running in JOINT_EVENTS:
        ys, ps = [], []
        for sid, c in preds.items():
            if c["mode"] != "rollout" or sid not in labels:
                continue
            L, tags = labels[sid]["label"], labels[sid]["task_tags"]
            if need_running and cls not in (tags.get("running_classes") or []):
                continue
            obs = next(g["observations"] for g in L["future_measurements"] if g["target_id"] == target)
            if not obs:
                continue
            acts_t = [d["time_hours"] for d in L["future_decisions"] if any(m["drug_class"] == cls and m["action"] in acts for m in d["members"])]
            hit = lambda v: v < thr if op == "<" else v > thr   # noqa: E731
            ys.append(int(any(hit(o["value"]) and any(o["lead_time_hours"] < a <= o["lead_time_hours"] + window for a in acts_t) for o in obs)))
            n = 0
            for s, traj in enumerate(c["decisions"]):
                a_t = [d["t_h"] for d in traj if any(m["drug_class"] == cls and m["action"] in acts for m in d["members"])]
                path = c["paths"][target][s]
                n += any(hit(path[k]) and any(grid[k] < a <= grid[k] + window for a in a_t) for k in range(len(grid)))
            ps.append(n / len(c["decisions"]))
        out[name] = {"origins": len(ys), "positives": int(sum(ys)), "auroc": auroc(ys, ps) if ys else None,
                     "brier": float(np.mean((np.array(ps) - np.array(ys)) ** 2)) if ys else None,
                     "observed_rate": float(np.mean(ys)) if ys else None, "simulated_rate": float(np.mean(ps)) if ps else None}
    return out


# ----------------------------------------------------------------------------- evaluator
def evaluate(*, subset_dir, predictions, output_dir, baseline=None, reference=None, bootstrap_replicates=500) -> dict[str, Any]:
    """``baseline`` = Persist T2 predictions (physiology skills, same denominator as T2); ``reference`` = a reference T3
    rollout (e.g. Persist's) for the count-CRPS skill."""
    subset_dir, output_dir = Path(subset_dir), Path(output_dir)
    root = subset_dir.parent
    resolver = load_frozen_medication_resolver(root / "drugkb" / "medication_resolver.json")
    classify_member = T1.member_classifier(root)
    gold, tags, stays = T2.load_gold(subset_dir)
    labels = {r["sample_id"]: r for r in P.read_jsonl(subset_dir / "private_labels.jsonl")}
    preds, issues, meta = load(predictions, resolver)
    preds = {k: v for k, v in preds.items() if k in gold}
    base = T2.load_predictions(baseline)[0] if baseline else None
    extra = {"schema_version": EVAL_SCHEMA, "task": "T3", "subset": str(subset_dir), "predictions": str(predictions),
             "predictions_sha256": hashlib.sha256(Path(predictions).read_bytes()).hexdigest(), "baseline": str(baseline) if baseline else None,
             "runs": dict(meta), "issues": dict(issues)}
    metrics = T2.evaluate_forecasts(gold=gold, tags=tags, stays=stays, forecasts={k: v["forecast"] for k, v in preds.items()},
                                    base_forecasts=base, bootstrap_replicates=bootstrap_replicates, output_dir=output_dir, extra_meta=extra,
                                    row_hook=sample_crps_hook(preds))
    rollouts = {k: v for k, v in preds.items() if v["mode"] == "rollout"}
    if rollouts:
        dec = decision_readouts(labels, stays, rollouts, classify_member)
        count_rows = dec.pop("_count_rows")
        if reference:
            ref = {k: v for k, v in load(reference, resolver)[0].items() if v["mode"] == "rollout" and k in rollouts}
            ref_rows = decision_readouts(labels, stays, ref, classify_member).pop("_count_rows")
            ids = {r["sample_id"] for r in ref_rows}
            m_c = _stay_mean([r for r in count_rows if r["sample_id"] in ids], "count_crps")
            r_c = _stay_mean(ref_rows, "count_crps")
            dec["count_crps_skill_vs_reference"] = (1 - m_c / r_c) if r_c else None
        metrics["decision_process"] = dec
        metrics["joint_events"] = joint_events(labels, rollouts)
        metrics["trajectories_per_origin"] = float(np.mean([v["S"] for v in rollouts.values()]))
        metrics["headline"].update({"count_crps": dec["count_crps"], "count_crps_skill_vs_reference": dec.get("count_crps_skill_vs_reference"),
                                    "pair_brier": dec["pair_brier"], "first_decision_r_at_1": dec["first_decision_as_t1"].get("r_at_1"),
                                    "hypotension_then_vaso_auroc": metrics["joint_events"]["hypotension_then_vaso_1h"]["auroc"]})
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n", encoding="utf-8")
    return metrics


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--subset-dir", required=True, type=Path)
    e.add_argument("--predictions", required=True, type=Path)
    e.add_argument("--output-dir", required=True, type=Path)
    e.add_argument("--baseline", type=Path, help="Persist T2 predictions of the same subset")
    e.add_argument("--reference", type=Path, help="reference T3 rollout (count-CRPS skill)")
    e.add_argument("--bootstrap", type=int, default=500)
    a = p.parse_args(argv)
    if a.cmd == "evaluate":
        m = evaluate(subset_dir=a.subset_dir, predictions=a.predictions, output_dir=a.output_dir, baseline=a.baseline, reference=a.reference,
                     bootstrap_replicates=a.bootstrap)
        print(json.dumps({"coverage": m["coverage"], "headline": m["headline"]}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
