#!/usr/bin/env bash
# End-to-end pipeline for one data source: build the dataset, fit the reference baselines, train TFT-multi (and optionally
# the comparison models), predict, evaluate, and run the treatment-edit (substitution) read-out.
#
#   bash scripts/run_tft_multi.sh <mimic|eicu|sicdb> <raw-data-root> [models…]      (default models: tft)
#   env: PYTHON (python3)  DEVICE (cpu|cuda)  EPOCHS (30)  HIDDEN (128)  SEED (training seed; outputs go to <model>~s<SEED>)
#
# Every step is skipped when its output exists, so an interrupted run is continued by running the script again.
set -euo pipefail
cd "$(dirname "$0")/.."
LIB=$1; RAW=$2; shift 2; MODELS=${*:-tft}
PYTHON=${PYTHON:-python3}
root=data/jab_${LIB}_v7; fits=models/v7/${LIB}/baselines; runs=runs/v7
rx() { echo "+ rxphys $*" >&2; ${PYTHON} -m rxphys "$@"; }
SUBSETS="test_time_natural_1000 test_decision_1000"

# 1. dataset: raw tables → 15-min timelines → forecast origins, splits and test subsets (data_process/)
[[ -f $root/manifest.json ]] || ${PYTHON} -m data_process build ${LIB} --source-root "$RAW"
for s in $SUBSETS; do [[ -d $root/$s ]] || ${PYTHON} -m data_process subsets --dataset-root $root; done
# T2 conditions (the realised future decisions) and the treatment-edit variants next to each test subset
[[ -f $root/test_decision_1000/t2_substitution.jsonl ]] || rx conditions --subset-dir $root/test_time_natural_1000 $root/test_decision_1000
[[ -f $root/test_decision_1000/init_substitution.jsonl ]] || rx conditions --init --subset-dir $root/test_decision_1000

# 2. persistence baseline (every skill score is relative to it) and the Active-list fit the caches need
[[ -f $fits/t1_fit.json ]] || rx baselines fit --dataset-root $root --output $fits/t1_fit.json
[[ -f $fits/t2_persist_fit.json ]] || rx baselines fit-physiology --dataset-root $root --output $fits/t2_persist_fit.json
for s in $SUBSETS; do
  o=$runs/t2/$LIB/persist/$s
  [[ -f $o/predictions.jsonl ]] || rx baselines predict --task t2 --fit $fits/t2_persist_fit.json --subset-dir $root/$s --output $o/predictions.jsonl
  [[ -f $o/variants.jsonl ]] || rx baselines predict --task t2 --fit $fits/t2_persist_fit.json --subset-dir $root/$s --variants --output $o/variants.jsonl
  rx t2 evaluate --subset-dir $root/$s --predictions $o/predictions.jsonl --baseline $o/predictions.jsonl --output-dir $o > /dev/null
done

# 3. neural models: training cache (60k training / 10k validation origins), training, prediction, evaluation
cache=models/v7/${LIB}/nets_cache
[[ -f $cache/meta.json ]] || rx nets cache --dataset-root $root --activelist-fit $fits/t1_fit.json --output $cache
for m in $MODELS; do
  name=$m${SEED:+~s$SEED}; out=models/v7/${LIB}/$name
  [[ -f $out/config.json ]] || rx nets train --model $m --cache $cache --output $out --epochs ${EPOCHS:-30} --hidden ${HIDDEN:-128} \
      ${SEED:+--seed $SEED} ${DEVICE:+--device $DEVICE}
  for s in $SUBSETS; do
    o=$runs/t2/$LIB/$name/$s
    [[ -f $o/predictions.jsonl ]] || rx nets predict --task t2 --model-dir $out --subset-dir $root/$s --output $o/predictions.jsonl ${DEVICE:+--device $DEVICE}
    rx t2 evaluate --subset-dir $root/$s --predictions $o/predictions.jsonl --baseline $runs/t2/$LIB/persist/$s/predictions.jsonl \
        --output-dir $o > /dev/null
  done
  # RQ5: edits of later decisions (substitution) and of the origin decision only (init)
  s=test_decision_1000; o=$runs/t2/$LIB/$name/$s
  [[ -f $o/variants.jsonl ]] || rx nets predict --task t2 --variants --model-dir $out --subset-dir $root/$s --output $o/variants.jsonl ${DEVICE:+--device $DEVICE}
  rx t2 substitution --subset-dir $root/$s --predictions $o/predictions.jsonl --variants-predictions $o/variants.jsonl --output $o/substitution.json > /dev/null
  [[ -f $o/init.jsonl ]] || rx init predict --model nets --model-dir $out --subset-dir $root/$s --output-dir $o ${DEVICE:+--device $DEVICE} > /dev/null
  rx t2 substitution --subset-dir $root/$s --predictions $o/predictions.jsonl --variants-predictions $o/init.jsonl \
      --variants-file init_substitution.jsonl --output $o/init_substitution.json > /dev/null
done
echo "done: results under $runs/t2/$LIB/; tables: python analysis/make_report_tables.py collect && … render" >&2
