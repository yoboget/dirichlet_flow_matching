#!/bin/bash
#SBATCH --job-name mel_sdm_sweep
#SBATCH --array=0-11
#SBATCH --error sbatch/error.e%A_%a
#SBATCH --output sbatch/out.o%A_%a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 1
#SBATCH --mem=32000
#SBATCH --partition shared-gpu,public-gpu
#SBATCH --time 02:00:00

# Sweep of the 'sdm' sampler (Simplex Diffusion Models, Algorithm 2) on Melanoma over churn:
#   churn : fraction of x_t forgotten at each step. 1 = fresh conditional sample ('unsid'), 0 = x_u = W x_t + (1 - W) e_x0
# One array task per (churn, seed): 4 x 3 = 12 tasks. Submit from the repo root:
#   mkdir -p sbatch && sbatch run_mel_sdm_sweep.sh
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
  seq.sif python -m train_dna --run_name Melanoma --batch_size 256 --print_freq 200 --wandb --dataset_type enhancer \
  --num_integration_steps 100 --model cnn --num_cnn_stacks 4 --cls_free_guidance --guidance_scale 0 \
  --clean_cls_ckpt_hparams workdir/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/lightning_logs/version_0/hparams.yaml \
  --clean_cls_ckpt workdir/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt \
  --target_class 13 --check_val_every_n_epoch 10 --subset_train_as_val --allow_nan_cfactor --all_class_inference \
  --probability_addition --fid_early_stop --mel_enhancer --validate --validate_on_test \
  --ckpt workdir/MEL_valOnTrain_epoch12Eval_uncondFID_FIDearlyS_probAddGuidance1_2024-01-08_16-29-33/epoch=1399-step=387800.ckpt \
  --flow_method sdm --churn "$C" --alpha_max 8 --seed "$SEED"
