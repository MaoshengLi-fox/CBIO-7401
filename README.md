# TFT-multi Under Scrutiny

Code for a reproducibility study of **TFT-multi** (He & Chiang, *Scientific Reports* 2025, [arXiv:2409.15586](https://arxiv.org/abs/2409.15586)), a Temporal Fusion Transformer that forecasts several ICU vital signs jointly. CBIO7401 course project (MBZUAI).

The original release contains only the model and a demo notebook. This repository rebuilds everything else: cohort extraction for MIMIC-IV, eICU-CRD and SICdb, the 15-minute timeline with a recorded-value mask, TFT-multi on that input, comparison models, the evaluation, and the script that collects every number of the final report from the evaluation files.

## Findings

| RQ | Question | Verdict |
|---|---|---|
| RQ1 | Does TFT-multi beat the baselines on MIMIC-IV? | **Partly confirmed.** Best on 4 of 5 vitals; mean BP MAE 8.23 mmHg (paper 7.4, within 15%). The baselines are substituted: the paper's Prophet and univariate TFT were not rebuilt, and they lose to persistence. |
| RQ2 | Is the gain caused by joint prediction? | **Not tested.** |
| RQ3 | Does the advantage survive a new hospital population? | **Partly tested.** Ranking holds when retrained on eICU-CRD and SICdb; transfer without retraining was not run. |
| RQ4 | Does more history help? | **Not tested.** |
| RQ5 | Do pressor "what-if" forecasts make clinical sense? | **Not confirmed.** Editing a later treatment decision moves the titrated vital against pharmacology (net direction −0.81 on MIMIC-IV). Editing only the first decision gives the expected sign (+0.94). |

Main accuracy numbers (MAE of the median forecast on charted values, MIMIC-IV, 1,000 test stays):

| Model | Mean BP | Pulse | SpO2 | Resp. rate | Temp. | WIS skill |
|---|---|---|---|---|---|---|
| Persistence | 10.30 | 7.42 | 1.86 | 3.86 | 0.321 | 0.000 |
| GBDT | 8.45 | 6.79 | 1.69 | 3.31 | **0.291** | 0.161 |
| Causal Transformer | 8.34 | 6.80 | 1.67 | 3.25 | 0.295 | 0.166 |
| **TFT-multi** | **8.23** | **6.70** | **1.64** | **3.20** | 0.292 | **0.181** |
| TFT-multi (paper) | 7.4 | 9.0 | 1.8 | 4.5 | 0.7 | – |

## Layout

```
data_process/        raw tables → frozen dataset: timelines, forecast origins, patient-level splits, test subsets
  mimic/ eicu/ sicdb/  one adapter per database (same state machine and origin sampler for all three)
rxphys/
  contract/          input / label schema, drug classes, medication resolver
  models/
    features.py      24 h history on a 15-min grid (values, masks, time since observation, event counts)
    nets/            TFT-multi (architectures.TFT), SepsisAgent world model, Causal Transformer; cache, training, inference
    baselines.py     persistence
    gbdt.py          gradient-boosted quantile regressors
  tasks/t2.py        forecast evaluation (MAE, WIS, interval coverage) and the treatment-edit read-out (RQ5)
  tasks/conditions.py  the realised future decisions and the edited treatment plans
configs/drugkb/      frozen drug knowledge base used to map medications to drug classes
analysis/            make_report_tables.py: evaluation files → summary JSON, tables and figure
scripts/             run_tft_multi.sh: the pipeline for one database
tests/               unit tests (causality of every model, feature shapes, evaluation)
```

TFT-multi is `rxphys/models/nets/architectures.py: TFT`: static covariate encoders, variable selection, LSTM encoder–decoder, static enrichment, causal interpretable multi-head attention and a joint quantile head (10/50/90%) over all targets, trained with the masked pinball loss (`modules.pinball`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[nets,gbdt,dev,report]"
python -m pytest -q              # 58 tests, no data needed
```

Data need PhysioNet credentialed access ([MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/)) or the SICdb licence ([SICdb v1.0.8](https://physionet.org/content/sicdb/)). No data, weights or patient-level outputs are in this repository.

## Reproduce

```bash
# one database: dataset → persistence → TFT-multi (+ comparison models) → evaluation → treatment-edit read-out
bash scripts/run_tft_multi.sh mimic /path/to/mimic-iv-3.1 tft sepsis ct
SEED=1 bash scripts/run_tft_multi.sh mimic /path/to/mimic-iv-3.1 tft      # seed replicate → models/v7/mimic/tft~s1

# GBDT (CPU)
python -m rxphys gbdt features --task t2 --dataset-root data/jab_mimic_v7 --activelist-fit models/v7/mimic/baselines/t1_fit.json --output models/v7/mimic/gbdt/cache/t2.npz
python -m rxphys gbdt fit --task t2 --cache models/v7/mimic/gbdt/cache/t2.npz --output models/v7/mimic/gbdt --setting causal
python -m rxphys gbdt predict --task t2 --model-dir models/v7/mimic/gbdt --activelist-fit models/v7/mimic/baselines/t1_fit.json \
    --subset-dir data/jab_mimic_v7/test_time_natural_1000 --output runs/v7/t2/mimic/gbdt/test_time_natural_1000/predictions.jsonl

# collect all numbers, then render tables and figure
python analysis/make_report_tables.py collect --runs runs/v7 --data data --output results/summary.json
python analysis/make_report_tables.py render --summary results/summary.json --output results/generated
```

Settings used in the report: 60,000 training and 10,000 validation origins per database, hidden size 128, Adam with learning rate 1e-3, batch 256, up to 30 epochs with early stopping (patience 5), three seeds for the neural models. Training one TFT-multi takes a few minutes on one GPU.

The results reported in the final report were produced with the original research codebase from which this repository was extracted; the extracted code passes the unit tests, but `scripts/run_tft_multi.sh` has not been re-run end to end from this repository. The author-code models in the report (RMSN, CRN, G-Net, CT) were run from their authors' repositories and are not included here.

## Deviations from the paper

MIMIC-IV v3.1 instead of v2.2; 24 h history and a 6 h horizon (ten forecast times) instead of 18.75 h / 25 steps of 15 min; all infusion decisions (7 drug classes × start/stop/up/down) as known future inputs instead of one binary pressor flag; laboratory values and comorbidity flags are not inputs; smaller model (hidden 128, one LSTM layer, four heads); Prophet, VAR and univariate TFT baselines not rebuilt. The full list is in the final report.

## References

- R. Y. He and J. N. Chiang. Simultaneous forecasting of vital sign trajectories in the ICU. *Scientific Reports* 15, 2025.
- B. Lim et al. Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting* 37(4), 2021.
- Original TFT-multi code: <https://github.com/rosie068/TFT-multi>
