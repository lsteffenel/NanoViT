#!/usr/bin/env bash
# Job Slurm (ROMEO / cluster GH200) : UN run d'entrainement NanoViT par job.
# Usage :
#   MODEL=MobileViTv4_XXS SEED=0 sbatch phase0/slurm_train.sh
#   MODEL=MobileViTv4_XS_carve SEED=0 CARVE=true CARVE_LAMBDA=0.002 CARVE_GATE_LR=0.3 sbatch phase0/slurm_train.sh
# Env optionnels : EPOCHS (300), WARMUP_EPOCHS (20), DATA_PATH (./data/imagenet), NPROC (nb de GPU du noeud).
#SBATCH --job-name=nanovit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

NPROC=${NPROC:-8}                 # = --gres=gpu:N
UPDATE_FREQ=2
BATCH=$(( 1024 / (UPDATE_FREQ * NPROC) ))   # batch TOTAL fixe a 1024 (BATCH*UPDATE_FREQ*NPROC)
LR=0.012                          # inchange, comparable DGX/ROMEO
EPOCHS=${EPOCHS:-300}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-20}
DATA_SET=${DATA_SET:-IMAGENET}
DATA_PATH=${DATA_PATH:-./data/imagenet}
SEED=${SEED:-0}
MODEL=${MODEL:?"export MODEL=... avant sbatch"}

mkdir -p logs
MODEL=$MODEL DATA_SET=$DATA_SET DATA_PATH=$DATA_PATH SEED=$SEED \
  BATCH=$BATCH UPDATE_FREQ=$UPDATE_FREQ LR=$LR WARMUP_EPOCHS=$WARMUP_EPOCHS EPOCHS=$EPOCHS \
  NPROC=$NPROC phase0/train.sh
