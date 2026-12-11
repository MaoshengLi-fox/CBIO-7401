"""``python -m data_process`` — one entry point for every dataset-side workflow.

    build     <mimic|eicu|sicdb> --source-root DIR [--max-stays N] [--config JSON] [--dataset-id ID] …
                raw tables → data/<dataset-id>/ (defaults from data_process/configs/<library>.json)
    dose-bins --work-root data/pipeline/mimic/build_jab_mimic_v7 --dataset-root data/jab_mimic_v7
                recompute the shared per-drug dose cut points from a staged MIMIC build (written next to the dataset)
    subsets   --dataset-root data/jab_<lib>_v7 [--natural-origins 1000 --decision-origins 1000 --only KIND …]
                test_time_natural_<N> / test_time_stratified / test_decision_<M> / test_time_allstays, bound to the lock
    relock    --dataset-root DIR …
                rebind published datasets to the current contract code hashes (no rebuild; records unchanged)
    properties --dataset-root data/jab_<lib>_v7 --output FILE [--split test --work-root DIR --max-stays N]
                density, measurement before decisions, charting delay, interruptions of one split (paper §4; read-only)

Build order: MIMIC first (its training split defines the shared dose bins), then eICU and SICdb (``dose_bins_path`` in
their configs), then ``subsets`` per dataset.

The three libraries are peers: ``data_process/<library>/`` turns that library's raw records into the unified stay
timeline; ``data_process/common/`` cuts, tags, publishes and locks.
"""

import argparse
import json
import sys
from pathlib import Path

from .common.build_config import LIBRARIES, BuildConfig
from .common.util import ROOT, json_text

DEFAULT_RESOLVER = ROOT / "configs/drugkb/knowledge_base/medication_resolver.json"


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m data_process", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="raw tables → data/<dataset-id>/")
    build.add_argument("library", choices=LIBRARIES)
    build.add_argument("--source-root", required=True, type=Path)
    build.add_argument("--resolver", type=Path, default=DEFAULT_RESOLVER)
    build.add_argument("--output-root", type=Path, help="default data/<dataset-id>")
    build.add_argument("--work-root", type=Path, help="default data/pipeline/<library>/build_<dataset-id>")
    build.add_argument("--config", type=Path, help="JSON overriding data_process/configs/<library>.json")
    build.add_argument("--dataset-id")
    build.add_argument("--max-stays", type=int)
    build.add_argument("--rxphys-root", type=Path)
    build.add_argument("--dry-run", action="store_true")

    bins = sub.add_parser("dose-bins", help="recompute shared dose bins from a staged MIMIC build")
    bins.add_argument("--work-root", required=True, type=Path)
    bins.add_argument("--dataset-root", required=True, type=Path)
    bins.add_argument("--min-count", type=int, default=50)

    subsets = sub.add_parser("subsets", help="evaluation subsets of a built dataset")
    subsets.add_argument("--dataset-root", required=True, type=Path)
    subsets.add_argument("--split", default="test")
    subsets.add_argument("--natural-origins", type=int, default=1000)
    subsets.add_argument("--decision-origins", type=int, default=1000, help="post-decision origins in test_decision_<M>")
    subsets.add_argument("--decision-per-stay", type=int, default=2)
    subsets.add_argument("--hospital-share-cap", type=float, default=0.10, help="eICU only: max share of one hospital")
    subsets.add_argument("--stratified-per-cell", type=int, default=60, help="origins per (activity × running group) cell")
    subsets.add_argument("--only", nargs="*", help="build only these kinds (time_natural time_stratified decision time_allstays)")

    relock = sub.add_parser("relock", help="rebind datasets to the current contract code hashes")
    relock.add_argument("--dataset-root", required=True, type=Path, nargs="+")

    props = sub.add_parser("properties", help="dataset properties of one split (density, confounding, delay, interruptions)")
    props.add_argument("--dataset-root", required=True, type=Path)
    props.add_argument("--work-root", type=Path, help="builder work directory holding canonical.sqlite (default: the manifest's)")
    props.add_argument("--split", default="test", choices=("train", "val", "test"))
    props.add_argument("--max-stays", type=int)
    props.add_argument("--output", required=True, type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "build":
            from .common.export import build_dataset
            config = BuildConfig.load(args.config, source=args.library, dataset_id=args.dataset_id)
            output_root = args.output_root or ROOT / "data" / config.dataset_id
            work_root = args.work_root or ROOT / "data/pipeline" / args.library / f"build_{config.dataset_id}"
            result = build_dataset(source_root=args.source_root, resolver_path=args.resolver, output_root=output_root,
                                   work_root=work_root, config=config, max_stays=args.max_stays, rxphys=args.rxphys_root,
                                   dry_run=args.dry_run, progress=_progress)
        elif args.command == "dose-bins":
            from .common.export import recompute_dose_bins
            result = recompute_dose_bins(work_root=args.work_root, dataset_root=args.dataset_root, min_count=args.min_count, progress=_progress)
        elif args.command == "subsets":
            from .common.subsets import build_subsets
            result = build_subsets(dataset_root=args.dataset_root, split=args.split, natural_origins=args.natural_origins,
                                   decision_origins=args.decision_origins, decision_per_stay=args.decision_per_stay,
                                   hospital_share_cap=args.hospital_share_cap, per_cell=args.stratified_per_cell, only=args.only,
                                   progress=_progress)
        elif args.command == "properties":
            from .common.properties import run
            result = run(args.dataset_root, work_root=args.work_root, split=args.split, max_stays=args.max_stays, progress=_progress)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            result = {"output": str(args.output), "seconds": result["seconds"]}
        else:
            from .common.lock import relock
            result = [relock(root, progress=_progress) for root in args.dataset_root]
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(f"data_process {args.command} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json_text(result))
    return 0
