#!/bin/bash

#SBATCH --job-name=stdp-only-hypersearch-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=10:00:00

# Slurm output files
#SBATCH --output=/home/rwhilton_umass_edu/Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/logs/v2/0-slurm-eval%A.out
#SBATCH --error=/home/rwhilton_umass_edu/Courses/691WM-Wearables-Seminar-Project/experiments/stdp_only/logs/v2/0-slurm-eval%A.err

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------
EXPERIMENT_NAME="stdp_only"

PROJECT_DIR="/home/rwhilton_umass_edu/Courses/691WM-Wearables-Seminar-Project"
EXPERIMENT_DIR="${PROJECT_DIR}/experiments/${EXPERIMENT_NAME}"

# --------------------------------------------------
# 2. Environment setup
# --------------------------------------------------

cd "${PROJECT_DIR}" || exit 1

source "${PROJECT_DIR}/.venv/bin/activate"

# --------------------------------------------------
# 3. CPU / GPU configuration
# --------------------------------------------------

# Prevent CPU thread oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Use unbuffered Python output for live log monitoring
export PYTHONUNBUFFERED=1

# --------------------------------------------------
# 4. Execution documentation
# --------------------------------------------------

echo "=========================================="
echo "STDP-ONLY OPTUNA HYPERPARAMETER SEARCH"
echo "=========================================="
echo "Job ID:       ${SLURM_JOB_ID}"
echo "Job name:     ${SLURM_JOB_NAME}"
echo "Node:         ${SLURMD_NODENAME}"
echo "CPUs:         ${SLURM_CPUS_PER_TASK}"
echo "GPU:          ${CUDA_VISIBLE_DEVICES}"
echo "Start time:   $(date)"
echo "Project:      ${PROJECT_DIR}"
echo "Experiments:  ${EXPERIMENT_DIR}"
echo "Python:       $(which python)"
echo "=========================================="

# --------------------------------------------------
# 5. Run Optuna
# --------------------------------------------------
# study name updated to v2 on 12/03/26
python pamap2_optuna.py \
    --script pamap2_mstdpet_bindsnet.py \
    --method stdp \
    --trials 3 \
    --study-name pamap2-stdp-v2 \
    --storage "sqlite:////${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/optuna.db" \
    --log-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/logs/v2" \
    --search-space experiments/${EXPERIMENT_NAME}/optuna_space.json \
    -- \
    --epochs 20 \
    --out-dir "${HOME}/Courses/691WM-Wearables-Seminar-Project/experiments/${EXPERIMENT_NAME}/training_runs/v2"

EXIT_CODE=$?

# --------------------------------------------------
# 6. Completion summary
# --------------------------------------------------

echo "=========================================="
echo "Job completed: $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "=========================================="

exit ${EXIT_CODE}