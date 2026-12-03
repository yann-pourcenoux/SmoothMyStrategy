#!/bin/bash
# usage: launch_rl.sh TAG SEED [extra hydra overrides...]
TAG=$1; SEED=$2; shift 2
# Run from the repo root.
W=$(pwd)
E=$W/docs/research/empirical
mkdir -p $E/rl
cd $W
rm -f $E/rl/${TAG}_s${SEED}.jsonl
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2 METRICS_JSONL=$E/rl/${TAG}_s${SEED}.jsonl \
  uv run python $E/scripts/rl_wrapper.py --config-name=train_single_ticker logging.online=false \
  run_parameters.seed=$SEED training.parameters.num_epochs=${NUM_EPOCHS:-10} \
  logging.logging_directory=outputs/$TAG/s$SEED hydra.run.dir=outputs/hydra/$TAG/s$SEED "$@" \
  > $E/rl/${TAG}_s${SEED}.log 2>&1
