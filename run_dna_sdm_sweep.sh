#!/bin/bash
#SBATCH --job-name fb_sdm_sweep
#SBATCH --array=0-11
#SBATCH --error sbatch/error.e%A_%a
#SBATCH --output sbatch/out.o%A_%a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 1
#SBATCH --mem=32000
#SBATCH --partition shared-gpu,public-gpu
#SBATCH --time 02:00:00

# Sweep of the 'sdm' sampler (Simplex Diffusion Models, Algorithm 2) on FlyBrain (DNA enhancer) over churn:
#   churn : fraction of x_t forgotten at each step. 1 = fresh conditional sample ('unsid'), 0 = x_u = W x_t + (1 - W) e_x0
# One array task per (churn, seed): 4 x 3 = 12 tasks. Submit from the repo root:
#   mkdir -p sbatch && sbatch run_dna_sdm_sweep.sh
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
  seq.sif python -m train_dna --run_name FlyBrain --batch_size 256 --print_freq 200 --wandb --dataset_type enhancer \
  --num_integration_steps 100 --model cnn --num_cnn_stacks 4 --cls_free_guidance --guidance_scale 0 \
  --clean_cls_ckpt_hparams workdir/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/lightning_logs/version_0/hparams.yaml \
  --clean_cls_ckpt workdir/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt \
  --target_class 2 --check_val_every_n_epoch 10 --subset_train_as_val --allow_nan_cfactor --all_class_inference \
  --probability_addition --fid_early_stop --validate --validate_on_test \
  --ckpt workdir/DNA_valOnTrain_epoch12Eval_uncondFID_FIDearlyS_probAddGuidance3_2024-01-07_16-23-01/epoch=1329-step=436240.ckpt \
  --flow_method sdm --churn "$C" --alpha_max 8 --seed "$SEED"
