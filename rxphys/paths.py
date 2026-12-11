"""Repository layout — the single place this convention is written down.

Git holds code and configuration only:

    rxphys/  data_process/  scripts/  tests/     code
    configs/drugkb/                              frozen Drug Knowledge Base (knowledge_base/: graph + medication resolver),
                                                 its RxNav snapshot manifest (snapshots/), and the human review inputs it was
                                                 built from (*_reviews.json[l])
    pyproject.toml  README.md  .gitignore  .env.example  scripts/site.env.example

Never in git (all paths below are relative to the checkout; on the cluster data/ models/ runs/ logs/ are symlinks into
RX_STORE = /nfs-stor/$USER/rxphys, made by scripts/bootstrap_account.sh; on the Mac they are the local mirror):

    data/jab_<source>_v7/                        datasets: splits, test subsets, T2 conditions, manifest / contract lock /
                                                 dose bins / audit, and the dataset's own drugkb/ copy (what evaluation reads)
    data/pipeline/                               builder work directories and caches
    models/v7/<source>/baselines/                Persist / Active-list / Pooled fits (t1_fit.json, t2_*_fit.json)
    models/v7/<source>/<model>[@setting]/        trained weights and caches (GBDT, neural nets, propensity models)
    runs/v7/<task>/<source>/<model>[@setting]/<subset>/   predictions + evaluation — inference results only
    logs/                                        scheduler state (logs/queue/), Slurm job logs (logs/slurm/), sync / prune logs
    $RX_STORE/venvs/, $RX_STORE/cache/           virtual environments, pip / Hugging Face caches (cluster only)
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

CONFIGS_DIR = PROJECT_ROOT / "configs"

DATA_DIR = PROJECT_ROOT / "data"
DRUG_SEED_INVENTORY_PATH = DATA_DIR / "pipeline" / "mimic" / "drug_seed_inventory.json"
DRUGKB_DIR = CONFIGS_DIR / "drugkb"
DRUG_KNOWLEDGE_BASE_DIR = DRUGKB_DIR / "knowledge_base"
DRUG_KNOWLEDGE_SNAPSHOTS_DIR = DRUGKB_DIR / "snapshots"
FROZEN_DRUG_SNAPSHOT_ID = "rxnav-20260901"
FROZEN_DRUG_SEED_INVENTORY_PATH = DRUG_KNOWLEDGE_SNAPSHOTS_DIR / FROZEN_DRUG_SNAPSHOT_ID / "source" / "drug_seed_inventory.json"

MODEL_PRESETS_PATH = CONFIGS_DIR / "llm" / "model_presets.json"
SERVE_PROFILES_PATH = CONFIGS_DIR / "llm" / "vllm_serve_profiles.json"
DRUGKB_REVIEWS_DIR = DRUGKB_DIR
DRUG_ALIAS_REVIEWS_PATH = DRUGKB_REVIEWS_DIR / "drug_alias_reviews.jsonl"
DRUG_IDENTITY_REVIEWS_PATH = DRUGKB_REVIEWS_DIR / "drug_identity_reviews.jsonl"
DRUG_RELATION_REVIEWS_PATH = DRUGKB_REVIEWS_DIR / "drug_relation_reviews.json"

