"""Markdown tables of evaluated runs laid out as ``<runs>/<task>/<lib>/<model>/<subset>/metrics.json``.

    python -m rxphys tables t1 [--root runs/v7] [--clinical]
    python -m rxphys tables t2 | t3 [--root runs/v7]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

T1_COLS = (("origins", "n", "{:d}"), ("with_decision", "dec", "{:d}"), ("timing_nll_smoothed", "NLL~", "{:.3f}"),
           ("timing_nll_smoothed_skill", "skill", "{:+.3f}"), ("timing_brier", "Brier", "{:.3f}"),
           ("auroc_within_1h", "AUC1h", "{:.3f}"), ("auroc_within_6h", "AUC6h", "{:.3f}"), ("ece_within_6h", "ECE6h", "{:.3f}"),
           ("c_index", "C", "{:.3f}"), ("r_at_1", "R@1", "{:.3f}"), ("r_at_5", "R@5", "{:.3f}"), ("member_f1", "mF1", "{:.3f}"),
           ("class_f1", "cF1", "{:.3f}"), ("action_f1", "aF1", "{:.3f}"), ("r_at_1_class_macro", "R@1macro", "{:.3f}"))


def fmt(v, spec="{:.3f}"):
    return "–" if v is None else spec.format(v)


def _runs(root: Path, task: str):
    """(lib, model, subset, metrics path, is_direct) for every evaluated run of ``task``."""
    base = root / task
    for m in sorted(base.glob("*/*/*/metrics.json")):
        yield (*m.parts[-4:-1], m, False)
    for m in sorted(base.glob("*/*/*/direct/metrics.json")):
        yield (*m.parts[-5:-2], m, True)


def t1_table(root: Path) -> str:
    lines = ["| lib | subset | model | " + " | ".join(c[1] for c in T1_COLS) + " |", "|" + "---|" * (3 + len(T1_COLS))]
    for lib, model, subset, m, _ in _runs(root, "t1"):
        h = json.loads(m.read_text())["headline"]
        lines.append(f"| {lib} | {subset} | {model} | " + " | ".join(fmt(h.get(k), f) for k, _, f in T1_COLS) + " |")
    return "\n".join(lines)


def t1_clinical(root: Path) -> str:
    lines = ["| lib | subset | model | read-out | n | pos | AUROC | AUPRC |", "|---|---|---|---|---|---|---|---|"]
    for lib, model, subset, m, _ in _runs(root, "t1"):
        for k, v in json.loads(m.read_text())["headline"]["clinical"].items():
            lines.append(f"| {lib} | {subset} | {model} | {k} | {v['n']} | {v['positives']} | {fmt(v['auroc'])} | {fmt(v['auprc'])} |")
    return "\n".join(lines)


def t2_table(root: Path) -> str:
    out = ["| lib | subset | model | n | WIS | skill | CRPS skill | MAE skill | CQR skill | cov80 | event AUROC | event Brier skill |",
           "|" + "---|" * 12]
    for lib, model, subset, m, _ in _runs(root, "t2"):
        d = json.loads(m.read_text())
        h = d["headline"]
        out.append(f"| {lib} | {subset} | {model} | {d['coverage']['scored']} | {fmt(h['physiology_macro_wis'], '{:.2f}')} | "
                   f"{fmt(h['physiology_macro_wis_skill'], '{:+.3f}')} | {fmt(h.get('physiology_macro_crps_skill'), '{:+.3f}')} | "
                   f"{fmt(h['physiology_macro_mae_skill'], '{:+.3f}')} | {fmt(h['physiology_macro_wis_cqr_skill'], '{:+.3f}')} | "
                   f"{fmt(h['physiology_macro_coverage_80'])} | {fmt(h['event_macro_auroc'])} | {fmt(h['event_macro_brier_skill'], '{:+.3f}')} |")
    return "\n".join(out)


def t3_table(root: Path) -> str:
    out = ["| lib | subset | model | mode | WIS skill | CRPS skill | cov80 | count CRPS | pair Brier | 1st-dec R@1 | exit AUROC | "
           "hypo→vaso AUROC | glc→insulin AUROC | rollout vs direct (CRPS) |", "|" + "---|" * 14]
    for lib, model, subset, m, direct in _runs(root, "t3"):
        d = json.loads(m.read_text())
        h = d["headline"]
        dp, je = d.get("decision_process") or {}, d.get("joint_events") or {}
        cmp = m.parent / "compare_rollout_vs_direct.json"
        gain = json.loads(cmp.read_text())["comparison"]["overall"]["relative_gain"] if cmp.exists() and not direct else None
        out.append(f"| {lib} | {subset} | {model} | {'direct' if direct else 'rollout'} | {fmt(h['physiology_macro_wis_skill'], '{:+.3f}')} | "
                   f"{fmt(h.get('physiology_macro_crps_skill'), '{:+.3f}')} | {fmt(h['physiology_macro_coverage_80'])} | {fmt(dp.get('count_crps'))} | "
                   f"{fmt(dp.get('pair_brier'), '{:.4f}')} | {fmt((dp.get('first_decision_as_t1') or {}).get('r_at_1'))} | "
                   f"{fmt((dp.get('icu_exit') or {}).get('auroc'))} | {fmt((je.get('hypotension_then_vaso_1h') or {}).get('auroc'))} | "
                   f"{fmt((je.get('hyperglycemia_then_insulin_2h') or {}).get('auroc'))} | {fmt(gain, '{:+.3f}')} |")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("t1", "t2", "t3"))
    p.add_argument("--root", type=Path, default=Path("runs/v7"))
    p.add_argument("--clinical", action="store_true", help="t1: the clinical start / wean read-outs")
    a = p.parse_args(argv)
    if a.task == "t1":
        print(t1_clinical(a.root) if a.clinical else t1_table(a.root))
    else:
        print(t2_table(a.root) if a.task == "t2" else t3_table(a.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
