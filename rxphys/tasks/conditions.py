"""T2 conditions — the realised future decisions a T2 model is given, as public files next to a test subset.

T2 conditions on what the clinicians actually did in (t, t + 6 h], revealed step by step (a model predicting knot τ may
use only the decisions at or before τ; the evaluator cannot see a model's inside, the time-shift substitution below is
the check).  The decisions come from the private labels, so these files are written by the organiser; they must never
be given to a T1 model (the first decision *is* the T1 gold).

Files (one line per origin of the subset, same order as ``input.jsonl``):

* ``t2_conditions.jsonl``       main setting — members {medication, identity, drug_class, action}, no dose;
* ``t2_conditions.dose.jsonl``  T2-dose — members also carry rate_before / rate_after / rate_std_unit / dose_bin;
* ``t2_conditions.co.jsonl``    T2-co — main members plus the future boluses and resuscitation fluids;
* ``t2_substitution.jsonl``     edited copies of the main conditions (§7 of the T2 spec), one line per variant:
  ``{"sample_id": "<base>~<kind>", "base_sample_id": …, "kind", "edit": {…}, "future_decisions": […]}``; a model predicts
  a variant exactly like its base origin (same ``input.jsonl`` record) with the edited decisions.

Substitution kinds (at most one variant per kind per origin, seeded by the sample id):

    delete       remove one future decision
    flip         reverse one single-member decision (up ↔ down, start ↔ stop)
    shift        delay one decision by 1 h (kept inside the horizon)
    irrelevant   replace the drug of one single-member decision by the subset's most common anticoagulant (no expected
                 effect on any target), same action
    insert_vaso  add a vasopressor start at 1 h when none is running and no decision falls in [0.5, 1.5] h
    insert_insulin  add an insulin start at 1 h under the same conditions for insulin

``--init`` writes ``init_substitution.jsonl`` for θ_init (``rxphys.models.init``): edits of the decision taken **at** the
origin (the substitution subset's origins all follow a decision) — ``flip`` (single member reversed, rates swapped),
``irrelevant`` (the drug replaced by the anticoagulant exemplar), ``delete`` (the decision undone) — stored as edits with the
edited members; models rebuild the edited input with ``rxphys.models.init.apply_edit``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from rxphys.contract.resolver import load_frozen_medication_resolver
from rxphys.models.features import medication_name, row_action

COND_SCHEMA = "rxtraj_jabctf_t2_conditions_7.0"
SUBST_SCHEMA = "rxtraj_jabctf_t2_substitution_7.0"
FLIP = {"up": "down", "down": "up", "start": "stop", "stop": "start"}
SHIFT_H = 1.0
INSERT_AT_H = 1.0
INSERT_CLEAR_H = 0.5
KINDS = ("delete", "flip", "shift", "irrelevant", "insert_vaso", "insert_insulin")
VASO, INSULIN, ANTICOAG = "vasopressor_inotrope", "insulin", "anticoagulant"


def _rng(sample_id: str, kind: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{sample_id}\0{kind}".encode()).hexdigest()[:16], 16))


def _member(m: dict, names: dict[str, str], *, dose: bool) -> dict[str, Any]:
    out = {"medication": names.get(m["concept_id"], m["concept_id"]), "identity": m["concept_id"], "drug_class": m["drug_class"],
           "action": m["action"]}
    if dose:
        out.update({k: m.get(k) for k in ("dose_available", "rate_before", "rate_after", "rate_std_unit", "dose_bin")})
    return out


def decisions(label: dict, names: dict[str, str], *, dose: bool = False) -> list[dict[str, Any]]:
    return [{"time_hours": d["time_hours"], "members": [_member(m, names, dose=dose) for m in d["members"]]} for d in label["future_decisions"]]


def substitutions(sample_id: str, decs: list[dict], running_classes: set[str], exemplars: dict[str, dict]) -> list[dict[str, Any]]:
    out = []

    def add(kind, new, edit):
        out.append({"sample_id": f"{sample_id}~{kind}", "base_sample_id": sample_id, "schema_version": SUBST_SCHEMA, "kind": kind,
                    "edit": edit, "future_decisions": sorted(new, key=lambda d: d["time_hours"])})

    singles = [i for i, d in enumerate(decs) if len(d["members"]) == 1 and d["members"][0]["action"] in FLIP]
    if decs:
        i = _rng(sample_id, "delete").randrange(len(decs))
        m = decs[i]["members"]
        add("delete", [d for j, d in enumerate(decs) if j != i],
            {"time_hours": decs[i]["time_hours"], "removed": [[x["drug_class"], x["action"]] for x in m], "added": []})
        j = _rng(sample_id, "shift").randrange(len(decs))
        t_new = min(decs[j]["time_hours"] + SHIFT_H, 6.0)
        if t_new > decs[j]["time_hours"] + 0.25:
            new = copy.deepcopy(decs)
            new[j]["time_hours"] = round(t_new, 4)
            add("shift", new, {"time_hours": decs[j]["time_hours"], "shifted_to_hours": round(t_new, 4),
                               "removed": [[x["drug_class"], x["action"]] for x in decs[j]["members"]], "added": []})
    if singles:
        i = _rng(sample_id, "flip").choice(singles)
        m = decs[i]["members"][0]
        new = copy.deepcopy(decs)
        new[i]["members"][0]["action"] = FLIP[m["action"]]
        add("flip", new, {"time_hours": decs[i]["time_hours"], "removed": [[m["drug_class"], m["action"]]],
                          "added": [[m["drug_class"], FLIP[m["action"]]]]})
        if ANTICOAG in exemplars:
            cands = [k for k in singles if decs[k]["members"][0]["drug_class"] != ANTICOAG]
            if cands:
                i = _rng(sample_id, "irrelevant").choice(cands)
                m = decs[i]["members"][0]
                new = copy.deepcopy(decs)
                new[i]["members"][0] = {**exemplars[ANTICOAG], "action": m["action"]}
                add("irrelevant", new, {"time_hours": decs[i]["time_hours"], "removed": [[m["drug_class"], m["action"]]],
                                        "added": [[ANTICOAG, m["action"]]]})
    clear = not any(abs(d["time_hours"] - INSERT_AT_H) <= INSERT_CLEAR_H for d in decs)
    for kind, cls in (("insert_vaso", VASO), ("insert_insulin", INSULIN)):
        if clear and cls not in running_classes and cls in exemplars:
            add(kind, decs + [{"time_hours": INSERT_AT_H, "members": [{**exemplars[cls], "action": "start"}]}],
                {"time_hours": INSERT_AT_H, "removed": [], "added": [[cls, "start"]]})
    return out


def _exemplars(labels: list[dict], names: dict[str, str]) -> dict[str, dict]:
    starts = {c: Counter() for c in (VASO, INSULIN, ANTICOAG)}
    for r in labels:
        for d in r["label"]["future_decisions"]:
            for m in d["members"]:
                if m["drug_class"] in starts:
                    starts[m["drug_class"]][m["concept_id"]] += 1
    return {c: {"medication": names.get(cnt.most_common(1)[0][0], cnt.most_common(1)[0][0]), "identity": cnt.most_common(1)[0][0],
                "drug_class": c} for c, cnt in starts.items() if cnt}


def _origin_member(row: dict, action: str) -> dict[str, Any]:
    """A model-visible row of the origin decision → a member with ``action`` (rates swapped when the action is reversed)."""
    before, after = row.get("rate_before"), row.get("rate_after")
    if action != row_action(row):
        before, after = after, before
    return {"medication": medication_name(row["item"]), "drug_class": row.get("drug_class"), "action": action,
            "dose_available": bool(row.get("dose_available")), "rate_before": before, "rate_after": after, "rate_std_unit": row.get("rate_std_unit")}


def init_substitutions(sample_id: str, rows: list[dict], exemplars: dict[str, dict]) -> list[dict[str, Any]]:
    """θ_init edits of the origin decision ``rows`` (``rxphys.models.init.origin_decision``)."""
    out = []
    pairs = [[r.get("drug_class"), row_action(r)] for r in rows]

    def add(kind, members, added):
        out.append({"sample_id": f"{sample_id}~init_{kind}", "base_sample_id": sample_id, "schema_version": SUBST_SCHEMA, "kind": f"init_{kind}",
                    "edit": {"time_hours": 0.0, "removed": pairs, "added": added, "members": members}})

    if not rows:
        return out
    add("delete", [], [])
    if len(rows) == 1 and row_action(rows[0]) in FLIP:
        r, a = rows[0], row_action(rows[0])
        add("flip", [_origin_member(r, FLIP[a])], [[r.get("drug_class"), FLIP[a]]])
        if ANTICOAG in exemplars and r.get("drug_class") != ANTICOAG:
            add("irrelevant", [{**exemplars[ANTICOAG], "action": a, "dose_available": False}], [[ANTICOAG, a]])
    return out


def build_init(subset_dir: Path) -> dict[str, Any]:
    from rxphys.models.init import INIT_FILE, origin_decision
    subset_dir = Path(subset_dir)
    resolver = load_frozen_medication_resolver(subset_dir.parent / "drugkb" / "medication_resolver.json")
    labels = [json.loads(l) for l in (subset_dir / "private_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    exemplars = _exemplars(labels, resolver.identity_surfaces())
    counts = Counter()
    with (subset_dir / INIT_FILE).open("w", encoding="utf-8") as f, (subset_dir / "input.jsonl").open(encoding="utf-8") as fi:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            counts["origins"] += 1
            rows = origin_decision(r["input"])
            counts["with_origin_decision"] += bool(rows)
            for v in init_substitutions(r["sample_id"], rows, exemplars):
                f.write(json.dumps(v) + "\n")
                counts["variant:" + v["kind"]] += 1
    return {"schema_version": SUBST_SCHEMA, "subset": subset_dir.name, "file": INIT_FILE, "counts": dict(counts)}


def build(subset_dir: Path, *, substitution: bool = True) -> dict[str, Any]:
    subset_dir = Path(subset_dir)
    resolver = load_frozen_medication_resolver(subset_dir.parent / "drugkb" / "medication_resolver.json")
    names = resolver.identity_surfaces()
    labels = [json.loads(l) for l in (subset_dir / "private_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    exemplars = _exemplars(labels, names)
    counts = Counter()
    with (subset_dir / "t2_conditions.jsonl").open("w", encoding="utf-8") as fm, \
         (subset_dir / "t2_conditions.dose.jsonl").open("w", encoding="utf-8") as fd, \
         (subset_dir / "t2_conditions.co.jsonl").open("w", encoding="utf-8") as fc, \
         (subset_dir / "t2_substitution.jsonl").open("w", encoding="utf-8") as fs:
        for r in labels:
            L, sid = r["label"], r["sample_id"]
            main = decisions(L, names)
            base = {"sample_id": sid, "schema_version": COND_SCHEMA}
            fm.write(json.dumps({**base, "setting": "main", "future_decisions": main}) + "\n")
            fd.write(json.dumps({**base, "setting": "dose", "future_decisions": decisions(L, names, dose=True)}) + "\n")
            co = L["future_co_interventions"]
            fc.write(json.dumps({**base, "setting": "co", "future_decisions": main, "co_interventions": {
                "boluses": [{"time_hours": b["time_hours"], "medication": names.get(b["concept_id"], b["concept_id"]),
                             "drug_class": b["drug_class"]} for b in co["boluses"]],
                "fluids": co["fluids"]}}) + "\n")
            counts["origins"] += 1
            counts["with_decisions"] += bool(main)
            if substitution:
                for v in substitutions(sid, main, set(r["task_tags"].get("running_classes") or []), exemplars):
                    fs.write(json.dumps(v) + "\n")
                    counts["variant:" + v["kind"]] += 1
    manifest = {"schema_version": COND_SCHEMA, "subset": subset_dir.name, "counts": dict(counts),
                "exemplars": {c: e["medication"] for c, e in exemplars.items()},
                "note": "derived from the private labels: T2 inputs only, never give to a T1 model"}
    (subset_dir / "t2_conditions.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset-dir", required=True, type=Path, nargs="+")
    p.add_argument("--no-substitution", action="store_true")
    p.add_argument("--init", action="store_true", help="write only init_substitution.jsonl (θ_init edits of the origin decision)")
    a = p.parse_args(argv)
    for s in a.subset_dir:
        print(json.dumps(build_init(s) if a.init else build(s, substitution=not a.no_substitution)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
