#!/bin/bash
# Evaluate seed ensembles (seeds 0-4 and 5-9) of every arm under $1 with the code at $2.
# Prints one tab-separated row per metric: arm, seeds, metric, value.
# Usage: ensemble_arms.sh <root> <checkout> <arm> [<arm> ...], with seed_0..seed_9 per arm.
root=$1; pin=$2; shift 2
cd $pin
for arm in "$@"; do
  for range in "0 1 2 3 4" "5 6 7 8 9"; do
    models=$(for s in $range; do ls $root/$arm/seed_$s/wandb/latest-run/files/model.pth; done)
    .venv/bin/python -m evaluation.ensemble train_multi_etf $models 2>/dev/null \
      | sed "s/^/$arm\t${range// /,}\t/; s/: /\t/"
  done
done
