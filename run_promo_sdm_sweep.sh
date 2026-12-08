#!/bin/bash
#SBATCH --job-name promo_sdm_sweep
#SBATCH --array=0-11
#SBATCH --error sbatch/error.e%A_%a
#SBATCH --output sbatch/out.o%A_%a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 1
#SBATCH --mem=32000
#SBATCH --partition shared-gpu,public-gpu
#SBATCH --time 06:00:00

# Sweep of the 'sdm' sampler (Simplex Diffusion Models, Algorithm 2) on Promoter over churn:
#   churn : fraction of x_t forgotten at each step. 1 = fresh conditional sample ('unsid'), 0 = x_u = W x_t + (1 - W) e_x0
# One array task per (churn, seed): 4 x 3 = 12 tasks. Submit from the repo root:
#   mkdir -p sbatch && sbatch run_promo_sdm_sweep.sh
# If you change CHURN or SEEDS, set --array=0-(len(CHURN) * len(SEEDS) - 1).
# W&B group: sdm_8.0_churn<churn>

CHURN=(0 0.05 0.25 0.5)
SEEDS=(0 1 2)

N_CHURN=${#CHURN[@]}
SEED=${SEEDS[$(( SLURM_ARRAY_TASK_ID / N_CHURN ))]}
C=${CHURN[$(( SLURM_ARRAY_TASK_ID % N_CHURN ))]}

echo "Running task index ${SLURM_ARRAY_TASK_ID} with churn=${C} seed=${SEED}"

srun apptainer exec --nv \
  --env LD_LIBRARY_PATH=/usr/local/cuda/compat:$LD_LIBRARY_PATH \
  seq.sif python -m train_promo \
  --run_name train_dirichlet_fm \
  --seed "$SEED" \
  --batch_size 128 \
  --wandb \
  --num_workers 4 \
  --check_val_every_n_epoch 5 \
  --num_integration_steps 100 \
  --validate \
  --validate_on_test \
  --ckpt workdir/promo_diri_2024-01-31_10-49-42/epoch=14-step=10380-Copy1.ckpt \
  --flow_method sdm \
  --churn "$C" \
  --alpha_max 8
