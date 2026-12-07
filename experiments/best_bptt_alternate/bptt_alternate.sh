#!/bin/bash

#SBATCH --job-name=stdp-close-every-sweep-v1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --constraint=sm_75

# 8 close-every values x 5 seeds = 40 runs
# Limit to 5 simultaneous jobs
#SBATCH --array=0-39%5

#SBATCH --output=/home/rwhilton_umass_edu/Courses/691WM-Wearables-Seminar-Project/experiments/best_bptt_alternate/logs/v1/0-slurm-%A_%a.out
#SBATCH --error=/home/rwhilton_umass_edu/Courses/691WM-Wearables-Seminar-Project/experiments/best_bptt_alternate/logs/v1/0-slurm%A_%a.err

set -euo pipefail

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------
EXPERIMENT_NAME="best_bptt_alternate"
PROJECT_DIR="$HOME/Courses/691WM-Wearables-Seminar-Project"
EXPERIMENT_DIR="${PROJECT_DIR}/experiments/${EXPERIMENT_NAME}"

# --------------------------------------------------
# 2. Environment setup
# --------------------------------------------------

cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

# --------------------------------------------------
# 3. Experiment configuration
# --------------------------------------------------

CLOSE_VALUES=(0 1 2 5 10 20 50 100)
SEEDS=(1 2 3 4 5)

# Map array task ID to close-every and seed
TASK_ID=$SLURM_ARRAY_TASK_ID

CLOSE_IDX=$((TASK_ID / 5))
SEED_IDX=$((TASK_ID % 5))

CLOSE_EVERY=${CLOSE_VALUES[$CLOSE_IDX]}
SEED=${SEEDS[$SEED_IDX]}

TAG="close-every-${CLOSE_EVERY}-seed-${SEED}"

echo "=========================================="
echo "Experiment: $TAG"
echo "Close every: $CLOSE_EVERY"
echo "Seed: $SEED"
echo "Slurm task: $TASK_ID"
echo "=========================================="

# --------------------------------------------------
# Run model
# --------------------------------------------------

python -u pamap2_mstdpet_bindsnet.py \
    --method "alt_close" \
    --out-dir "${EXPERIMENT_DIR}/training_runs/v1" \
    --epochs 30 \
    --batch-size 16 \
    --hidden 256 \
    --max-p 0.5 \
    --gamma 0.75 \
    --pop 8 \
    --fan-in 4 \
    --inh 0.6 \
    --hid-rate 0.135 \
    --out-rate 0.08 \
    --lr 0.25 \
    --lr-hidden 0.01 \
    --lr-decay 0.975 \
    --a-minus -0.75 \
    --close-every "$CLOSE_EVERY" \
    --close-steps 3 \
    --p-off 0.125 \
    --p-on 0.05 \
    --rb-lr 0.0005 \
    --rb-lam 0.06 \
    --rb-mu 0.2 \
    --rb-slope 0.25 \
    --seed "$SEED" \
    --tag "$TAG"

echo "Finished: $TAG"
