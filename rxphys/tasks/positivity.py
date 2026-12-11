"""Positivity (paper §4.3, D3): how likely each decision is in each state, from a propensity model fitted on the train split.

    python -m rxphys positivity fit     --dataset-root data/jab_mimic_v7 --output models/v7/mimic/positivity/propensity.pkl [--n 30000]
    python -m rxphys positivity predict --model … --subset-dir data/jab_mimic_v7/test_time_natural_1000 --output runs/v7/positivity/mimic/<subset>/propensity.jsonl
    python -m rxphys positivity summarize --subset-dir … --propensity … --output …/summary.json

For every drug class × action (start / stop / up / down) the model estimates P(a decision containing that member within 6 h |
history), using the GBDT's input-only state vector (``features.summary_vector``) and one histogram gradient-boosted
classifier per pair.  A pair is *feasible* at an origin only if it can happen there: ``start`` when no infusion of the class
is running, ``stop`` / ``up`` / ``down`` when one is.  ``summarize`` reports, per pair and per state stratum (current MAP
< 65 / ≥ 65 / missing; on a vasopressor or not), the distribution of the propensities over feasible origins and the shares
below 0.01 / 0.02 / 0.05 / 0.1 — the candidates for the "supported range" threshold.  The per-origin propensities are kept
for stratifying the substitution tests (R2).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rxphys.contract.drug_classes import DRUG_CLASSES
from rxphys.contract.jab import DECISION_ACTIONS
from rxphys.models import features as F
from rxphys.models.data import read_jsonl, sample_lines, subset_inputs, write_jsonl

PAIRS = tuple((c, a) for c in DRUG_CLASSES for a in DECISION_ACTIONS)
THRESHOLDS = (0.01, 0.02, 0.05, 0.1)
MIN_POSITIVES = 20
STATS_RECORDS = 5000


def running_classes(inp: dict) -> set[str]:
    return {a.get("drug_class") or "other" for a in inp.get("active_medications") or []}


def feasible(pair: tuple[str, str], running: set[str]) -> bool:
    return (pair[1] == "start") != (pair[0] in running)


def observed_pairs(label: dict) -> set[tuple[str, str]]:
    return {(m.get("drug_class") or "other", m.get("action")) for d in label["future_decisions"] for m in d["members"]}


def fit(dataset_root: Path, *, n: int = 30000, seed: int = 20261003, max_iter: int = 200) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    records = list(sample_lines(Path(dataset_root) / "train", n, seed))
    stats = F.TargetStats.fit(r["input"] for r, _ in records[:STATS_RECORDS])
    X = np.stack([F.summary_vector(F.encode(r["input"], stats))[0] for r, _ in records])
    running = [running_classes(r["input"]) for r, _ in records]
    seen = [observed_pairs(l["label"]) for _, l in records]
    models, report = {}, {}
    for pair in PAIRS:
        idx = np.array([i for i, run in enumerate(running) if feasible(pair, run)], dtype=int)
        y = np.array([pair in seen[i] for i in idx], dtype=np.int8)
        report["|".join(pair)] = {"feasible": int(len(idx)), "positives": int(y.sum())}
        if len(idx) == 0:
            continue
        if y.sum() < MIN_POSITIVES or y.sum() == len(y):
            models[pair] = float((y.sum() + 0.5) / (len(y) + 1))                    # too rare to model: the smoothed rate
            continue
        clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                             early_stopping=True, validation_fraction=0.1, random_state=seed)
        clf.fit(X[idx], y)
        models[pair] = clf
    return {"schema_version": "rxphys_propensity_1.0", "dataset": Path(dataset_root).name, "n": len(records), "stats": stats.to_dict(),
            "models": models, "report": report, "seconds": round(time.time() - t0, 1)}


def load(path: Path) -> dict:
    with Path(path).open("rb") as fi:
        return pickle.load(fi)


def score(model: dict, inputs: list[dict]) -> list[dict[str, float]]:
    """Per input, {"class|action": propensity} over the feasible pairs."""
    stats = F.TargetStats.from_dict(model["stats"])
    X = np.stack([F.summary_vector(F.encode(inp, stats))[0] for inp in inputs])
    running = [running_classes(inp) for inp in inputs]
    out: list[dict[str, float]] = [{} for _ in inputs]
    for pair, m in model["models"].items():
        idx = [k for k, run in enumerate(running) if feasible(pair, run)]
        if not idx:
            continue
        p = np.full(len(idx), m) if isinstance(m, float) else m.predict_proba(X[idx])[:, 1]
        for k, v in zip(idx, p):
            out[k]["|".join(pair)] = float(v)
    return out


def marginal_rates(model: dict) -> dict[str, float]:
    """P̄(pair): the smoothed share of feasible training origins in which the pair occurred (the stabilising numerator)."""
    return {k: (r["positives"] + 0.5) / (r["feasible"] + 1) for k, r in model["report"].items() if r["feasible"]}


def predict(model: dict, subset_dir: Path, inputs_path: Path | None = None) -> list[dict]:
    inputs = subset_inputs(subset_dir, inputs_path)
    ids = list(inputs)
    return [{"sample_id": i, "propensity": {k: round(v, 5) for k, v in p.items()}}
            for i, p in zip(ids, score(model, [inputs[i] for i in ids]))]


def _dist(v: list[float]) -> dict:
    a = np.asarray(v, float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 4), "p10": round(float(np.quantile(a, 0.1)), 4),
            "p50": round(float(np.median(a)), 4), "p90": round(float(np.quantile(a, 0.9)), 4),
            **{f"share_lt_{t}": round(float((a < t).mean()), 4) for t in THRESHOLDS}}


def summarize(subset_dir: Path, propensity: Path) -> dict:
    tags = {r["sample_id"]: r.get("task_tags") or {} for r in read_jsonl(Path(subset_dir) / "private_labels.jsonl")}
    labels = {r["sample_id"]: r["label"] for r in read_jsonl(Path(subset_dir) / "private_labels.jsonl")}
    cells = defaultdict(list)
    observed = defaultdict(list)
    for r in read_jsonl(propensity):
        t = tags.get(r["sample_id"], {})
        strata = {"all": "all", "map": t.get("map_stratum", "missing"), "vaso": "on_vasopressor" if t.get("on_vasopressor") else "no_vasopressor"}
        seen = observed_pairs(labels[r["sample_id"]]) if r["sample_id"] in labels else set()
        for key, p in r["propensity"].items():
            for axis, value in strata.items():
                cells[(key, axis, value)].append(p)
            observed[key].append((p, tuple(key.split("|")) in seen))
    out = defaultdict(dict)
    for (key, axis, value), v in sorted(cells.items()):
        out[key][f"{axis}:{value}"] = _dist(v)
    for key, pairs in observed.items():                                  # calibration check: mean propensity vs observed rate
        out[key]["observed_rate"] = round(float(np.mean([o for _, o in pairs])), 4)
    pooled = [p for (k, axis, _), v in cells.items() if axis == "all" for p in v]
    return {"schema_version": "rxphys_positivity_summary_1.0", "subset": Path(subset_dir).name,
            "feasible_pairs_all": _dist(pooled) if pooled else None, "by_pair": dict(out)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--dataset-root", required=True, type=Path)
    f.add_argument("--output", required=True, type=Path)
    f.add_argument("--n", type=int, default=30000)
    q = sub.add_parser("predict")
    q.add_argument("--model", required=True, type=Path)
    q.add_argument("--subset-dir", required=True, type=Path)
    q.add_argument("--inputs", type=Path)
    q.add_argument("--output", required=True, type=Path)
    s = sub.add_parser("summarize")
    s.add_argument("--subset-dir", required=True, type=Path)
    s.add_argument("--propensity", required=True, type=Path)
    s.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    if a.cmd == "fit":
        m = fit(a.dataset_root, n=a.n)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("wb") as fo:
            pickle.dump(m, fo)
        a.output.with_suffix(".report.json").write_text(json.dumps({k: v for k, v in m.items() if k != "models"}, indent=1), encoding="utf-8")
        print(json.dumps({"output": str(a.output), "n": m["n"], "seconds": m["seconds"]}))
    elif a.cmd == "predict":
        m = load(a.model)
        print(json.dumps({"predictions": write_jsonl(a.output, predict(m, a.subset_dir, a.inputs)), "output": str(a.output)}))
    else:
        out = summarize(a.subset_dir, a.propensity)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({"output": str(a.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
