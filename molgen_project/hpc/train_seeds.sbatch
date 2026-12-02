#!/bin/bash
# Several seeds of one configuration (a SLURM job array), for mean +- confidence interval.
#   sbatch hpc/embed_cache.sbatch                      # once, first
#   sbatch hpc/train_seeds.sbatch                      # main model, seeds 0-2
#   TAG=esm150M_shuffled EXTRA_ARGS="--shuffle-proteins" sbatch hpc/train_seeds.sbatch      # control
#   TAG=scratch EXTRA_ARGS="--encoder scratch" sbatch hpc/train_seeds.sbatch                # old encoder
#   TAG=esm150M_adapter1 EXTRA_ARGS="--esm-adapter-layers 1" sbatch hpc/train_seeds.sbatch  # ablation
#   TAG=esm150M_aug EXTRA_ARGS="--smiles-augment 0.5" sbatch hpc/train_seeds.sbatch         # ablation
# then:  python experiments/aggregate_seeds.py "runs/esm150M_seed*" --out results/esm150M
#        python experiments/aggregate_seeds.py "runs/esm150M_seed*" --vs "runs/scratch_seed*" --out results/esm_vs_scratch
# Starting-point settings, not tuned. Each array task is an independent job (own GPU).
#SBATCH --job-name=molgen-seeds
#SBATCH --partition=gpu            # <- site specific
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load python/3.11 cuda/12.1    # <- same modules as in setup_env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

SEED="${SLURM_ARRAY_TASK_ID}"
TAG="${TAG:-esm150M}"
RUN="runs/${TAG}_seed${SEED}"
ESM_DIR="${ESM_DIR:-$HOME/models/esm2_150M}"
PAIRS="${PAIRS:-data/kinase_binders.csv}"
ZINC="${ZINC:-data/zinc250k.smi}"
CACHE="${CACHE:-data/esm2_150M_cache.pt}"

python experiments/run_experiment.py \
    --csv "$PAIRS" --pretrain-smiles "$ZINC" --out "$RUN" --seed "$SEED" \
    --encoder esm --esm-model "$ESM_DIR" --esm-cache "$CACHE" --esm-adapter-layers 0 \
    --d-model 512 --nhead 8 --num-layers 6 \
    --pretrain-epochs 10 --pretrain-batch-size 256 --pretrain-lr 5e-4 \
    --epochs 30 --batch-size 64 --lr 2e-4 --protein-dropout 0.15 \
    --amp bf16 --num-workers 6 --auto-resume \
    --n-eval-proteins 20 --n-samples 300 --device cuda ${EXTRA_ARGS:-}
