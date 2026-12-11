"""``python -m rxphys <command> …`` — one entry point; every command forwards its arguments to a module's ``main``.

Evaluation (``rxphys.tasks``)
    t1 evaluate …                    T1 read-outs (``tasks.t1``)
    t2 evaluate | compare | substitution …
    t3 evaluate …
    conditions --subset-dir … [--init]   T2 conditions + substitution variants (--init: θ_init edits) next to a test subset
    positivity fit | predict | summarize …   propensity of every drug class × action per state (paper §4.3)
    tables t1 | t2 | t3 [--root …]   Markdown tables of evaluated runs

Models (``rxphys.models``)
    baselines fit | fit-physiology | predict …     Persist / Active-list (T1, T2, T3)
    gbdt features | fit | predict …                GBDT (T1, T2 settings, T3)
    nets cache | train | predict | recipe …        TFT-multi, SepsisAgent world model, Causal Transformer (torch)
    init predict …                                 θ_init: the origin decision edited, usual care after it (nets / gbdt / persist)

Data and files
    data …                           ``python -m data_process`` (build / dose-bins / subsets / relock)
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {"t1": "rxphys.tasks.t1", "t2": "rxphys.tasks.t2", "t3": "rxphys.tasks.t3", "conditions": "rxphys.tasks.conditions",
            "tables": "rxphys.tasks.tables", "positivity": "rxphys.tasks.positivity", "baselines": "rxphys.models.baselines", "gbdt": "rxphys.models.gbdt",
            "nets": "rxphys.models.nets", "init": "rxphys.models.init", "data": "data_process.cli"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    module = importlib.import_module(COMMANDS[argv[0]])
    return int(module.main(argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
