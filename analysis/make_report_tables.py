"""Collect the numbers of the final report from evaluated runs and render its tables and figures.

    python analysis/make_report_tables.py collect --runs runs/v7 --data data --output results/summary.json
    python analysis/make_report_tables.py render  --summary results/summary.json --output report/generated

``collect`` reads only ``runs/v7/t2/<source>/<model>/<subset>/{metrics,substitution,init_substitution}.json`` (written by
``python -m rxphys t2 evaluate`` / ``t2 substitution``) and the dataset manifests; it needs the standard library only.
``render`` writes LaTeX table bodies and the PDF figures used by ``report/main.tex`` (needs matplotlib).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SOURCES = ("mimic", "eicu", "sicdb")
VITALS = ("blood_pressure.mean", "heart_rate", "oxygen_saturation", "respiratory_rate", "body_temperature")
VITAL_LABEL = {"blood_pressure.mean": "Mean BP (mmHg)", "heart_rate": "Pulse (bpm)", "oxygen_saturation": r"SpO$_2$ (\%)",
               "respiratory_rate": "Resp.\\ rate (/min)", "body_temperature": r"Temp.\ ($^\circ$C)"}
# models of the accuracy table: (run name, display name)
MODELS = (("persist", "Persistence"), ("gbdt", "GBDT"), ("sepsis", "SepsisAgent WM"), ("ct", "Causal Transformer"),
          ("rmsn", "RMSN (orig.\\ code)"), ("gnet", "G-Net (orig.\\ code)"), ("crn", "CRN (orig.\\ code)"),
          ("ct_orig", "CT (orig.\\ code)"), ("tft", "TFT-multi (ours)"))
SEEDS = ("tft", "tft~s1", "tft~s2")
ABLATIONS = ("tft", "tft@action_blind", "tft@available", "tft~b300k")
PAPER_MAE = {"blood_pressure.mean": 7.4, "heart_rate": 9.0, "oxygen_saturation": 1.8, "respiratory_rate": 4.5, "body_temperature": 0.7}
PAPER_BASELINES = {"Prophet": {"blood_pressure.mean": 13.4, "heart_rate": 10.9, "oxygen_saturation": 1.7, "respiratory_rate": 5.6, "body_temperature": 3.6},
                   "TFT$\\times$5": {"blood_pressure.mean": 11.9, "heart_rate": 13.4, "oxygen_saturation": 14.4, "respiratory_rate": 4.0, "body_temperature": 1.3}}
EDIT_KINDS = ("insert_vaso", "insert_insulin", "delete", "flip", "shift", "irrelevant")
INIT_KINDS = ("init_delete", "init_flip", "init_irrelevant")
NATURAL, DECISION = "test_time_natural_1000", "test_decision_1000"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect(runs: Path, data: Path) -> dict:
    out: dict = {"accuracy": {}, "substitution": {}, "cohort": {}}
    names = {m for m, _ in MODELS} | set(SEEDS) | set(ABLATIONS)
    for src in SOURCES:
        for m in sorted(names):
            for sub in (NATURAL, DECISION):
                d = _load(runs / "t2" / src / m / sub / "metrics.json")
                if d is None:
                    continue
                pt, h = d["physiology"]["per_target"], d["headline"]
                out["accuracy"][f"{src}|{m}|{sub}"] = {
                    "wis_skill": h.get("physiology_macro_wis_skill"), "coverage_80": h.get("physiology_macro_coverage_80"),
                    "ci95_macro_wis_skill": d.get("ci95", {}).get("macro"), "hypotension_auroc": h.get("hypotension_auroc"),
                    "per_vital": {v: {k: pt[v].get(k) for k in ("mae", "baseline_mae", "coverage_80", "interval_width", "wis", "observations", "stays")}
                                  for v in VITALS if v in pt}}
        for m in ("persist", "gbdt", "tft", "sepsis", "ct"):
            for fn in ("substitution.json", "init_substitution.json"):
                d = _load(runs / "t2" / src / m / DECISION / fn)
                if d is None:
                    continue
                kinds = {}
                for k, v in d["by_kind"].items():
                    kinds[k] = {x: v.get(x) for x in ("expected_comparisons", "response_rate", "net_direction", "placebo_response_rate")}
                    kinds[k]["titration"] = v.get("titration")
                    kinds[k]["onset_jump_share"] = (v.get("onset_jump") or {}).get("share_gt_0.1sd")
                # titration cells (target = the titration variable of the edited drug class) pooled over all edit kinds
                tit = [v["titration"] for v in d["by_kind"].values() if v.get("titration") and v["titration"].get("comparisons")]
                n = sum(t["comparisons"] for t in tit)
                r = sum(t["comparisons"] * (t.get("response_rate") or 0.0) for t in tit)
                net = sum(t["comparisons"] * (t.get("response_rate") or 0.0) * (t.get("net_direction") or 0.0) for t in tit)
                out["substitution"][f"{src}|{m}|{fn}"] = {"by_kind": kinds, "pooled_titration": {"n": n, "response_rate": r / n if n else None,
                                                                                             "net_direction": net / r if r else None}}
        man = _load(data / f"jab_{src}_v7" / "manifest.json")
        if man:
            sp = man["splits"]
            out["cohort"][src] = {s: {"stays": sp[s]["stays"], "patients": sp[s]["patients"], "origins": sp[s]["records"]} for s in ("train", "val", "test")}
    return out


def _f(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def render(summary: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    acc = summary["accuracy"]
    # ---- Table: per-vital MAE on the main subset, MIMIC-IV and eICU-CRD ------------------------------------------------
    for src in ("mimic", "eicu", "sicdb"):
        rows = []
        present = [(m, n) for m, n in MODELS if f"{src}|{m}|{NATURAL}" in acc]
        best = {v: min(acc[f"{src}|{m}|{NATURAL}"]["per_vital"][v]["mae"] for m, _ in present if m != "persist") for v in VITALS}
        for m, name in present:
            r = acc[f"{src}|{m}|{NATURAL}"]
            cells = []
            for v in VITALS:
                x = r["per_vital"][v]["mae"]
                nd = 2 if v != "body_temperature" else 3
                s = _f(x, nd)
                cells.append(f"\\textbf{{{s}}}" if m != "persist" and abs(x - best[v]) < 1e-9 else s)
            rows.append(f"{name} & " + " & ".join(cells) + f" & {_f(r['wis_skill'], 3)} \\\\")
        if src == "mimic":
            rows.append("\\midrule")
            for name, vals in PAPER_BASELINES.items():
                rows.append(f"{name} (paper) & " + " & ".join(_f(vals[v], 1) for v in VITALS) + " & -- \\\\")
            rows.append("TFT-multi (paper) & " + " & ".join(_f(PAPER_MAE[v], 1) for v in VITALS) + " & -- \\\\")
        (outdir / f"tab_mae_{src}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # ---- Table: seeds and ablations of TFT-multi ----------------------------------------------------------------------
    rows = []
    for src in SOURCES:
        ws = [acc[f"{src}|{m}|{NATURAL}"]["wis_skill"] for m in SEEDS if f"{src}|{m}|{NATURAL}" in acc]
        maps = [acc[f"{src}|{m}|{NATURAL}"]["per_vital"]["blood_pressure.mean"]["mae"] for m in SEEDS if f"{src}|{m}|{NATURAL}" in acc]
        mean = lambda xs: sum(xs) / len(xs)                                                                     # noqa: E731
        sd = lambda xs: (sum((x - mean(xs)) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else float("nan")  # noqa: E731
        def g(m, key="wis_skill"):
            r = acc.get(f"{src}|{m}|{NATURAL}")
            return None if r is None else r[key]
        rows.append(f"{ {'mimic': 'MIMIC-IV', 'eicu': 'eICU-CRD', 'sicdb': 'SICdb'}[src]} & {_f(mean(ws), 3)} $\\pm$ {_f(sd(ws), 3)} & "
                    f"{_f(mean(maps), 2)} $\\pm$ {_f(sd(maps), 2)} & {_f(g('tft@action_blind'), 3)} & {_f(g('tft@available'), 3)} & {_f(g('tft~b300k'), 3)} \\\\")
    (outdir / "tab_seeds_ablation.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # ---- Table: substitution read-outs of TFT-multi -------------------------------------------------------------------
    sub = summary["substitution"]
    rows = []
    label = {"insert_vaso": "Insert vasopressor", "insert_insulin": "Insert insulin", "delete": "Delete decision", "flip": "Reverse decision",
             "shift": "Shift decision in time", "irrelevant": "Irrelevant drug"}
    for k in EDIT_KINDS:
        cells = []
        for src in SOURCES:
            x = sub.get(f"{src}|tft|substitution.json", {}).get("by_kind", {}).get(k)
            cells.append("--" if x is None else f"{_f(100 * x['response_rate'], 0)}\\% / {_f(x['net_direction'])}")
        rows.append(f"{label[k]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    cells = []
    for src in SOURCES:
        p = sub.get(f"{src}|tft|substitution.json", {}).get("pooled_titration", {})
        cells.append(f"{_f(100 * p['response_rate'], 0)}\\% / {_f(p['net_direction'])}" if p.get("n") else "--")
    rows.append("Titration cells, pooled & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    for k, lab in (("init_flip", "Origin decision reversed"), ("init_delete", "Origin decision deleted")):
        cells = []
        for src in SOURCES:
            x = sub.get(f"{src}|tft|init_substitution.json", {}).get("by_kind", {}).get(k)
            cells.append("--" if x is None else f"{_f(100 * x['response_rate'], 0)}\\% / {_f(x['net_direction'])}")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (outdir / "tab_rq5.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # ---- Figure: net direction, future decision edited vs origin decision edited -------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    models = (("gbdt", "GBDT"), ("sepsis", "SepsisAgent"), ("ct", "CT"), ("tft", "TFT-multi"))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.8), sharey=True)
    for ax, src, title in zip(axes, SOURCES, ("MIMIC-IV", "eICU-CRD", "SICdb")):
        ys = list(range(len(models)))
        fut, ini = [], []
        for m, _ in models:
            p = sub.get(f"{src}|{m}|substitution.json", {}).get("pooled_titration", {})
            fut.append(p.get("net_direction") or 0.0)
            x = sub.get(f"{src}|{m}|init_substitution.json", {}).get("by_kind", {}).get("init_flip", {})
            ini.append((x.get("titration") or {}).get("net_direction") or 0.0)
        h = 0.36
        ax.barh([y + h / 2 + 0.02 for y in ys], fut, height=h, color="#f47230", label="later decision edited")
        ax.barh([y - h / 2 - 0.02 for y in ys], ini, height=h, color="#257de0", label="first decision edited")
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(title, fontsize=8, color="#191919")
        ax.set_yticks(ys, [n for _, n in models])
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xlabel("net direction on titration targets (+1 = always the pharmacological sign)")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, loc="upper center", ncol=2, frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.78, bottom=0.24, wspace=0.12)
    fig.savefig(outdir / "fig_direction.pdf")
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--runs", type=Path, default=Path("runs/v7"))
    c.add_argument("--data", type=Path, default=Path("data"))
    c.add_argument("--output", type=Path, default=Path("results/summary.json"))
    r = sp.add_parser("render")
    r.add_argument("--summary", type=Path, default=Path("results/summary.json"))
    r.add_argument("--output", type=Path, default=Path("report/generated"))
    a = p.parse_args(argv)
    if a.cmd == "collect":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(collect(a.runs, a.data), indent=1), encoding="utf-8")
    else:
        render(json.loads(a.summary.read_text(encoding="utf-8")), a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
