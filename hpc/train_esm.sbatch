#!/bin/bash
# Full pipeline: embed proteins with ESM-2 -> pre-train on ZINC -> fine-tune on kinase pairs -> evaluate
# on held-out proteins -> protein-use diagnostic. Submit from the project folder:  sbatch hpc/train_esm.sbatch
#
# Starting-point settings, NOT tuned: the larger decoder has never been trained here (only tiny CPU
# runs were possible while writing this), so check the first epochs' losses and adjust.
#SBATCH --job-name=molgen-esm
#SBATCH --partition=gpu            # <- site specific
#SBATCH --gres=gpu:1               # one GPU is enough: ESM-2 is frozen and cached, the decoder is small
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00            # <- the longest your queue allows; the job resumes if requeued
#SBATCH --requeue
#SBATCH --signal=B:USR1@300        # warn 5 minutes before the time limit
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load python/3.11 cuda/12.1    # <- same modules as in setup_env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # compute nodes: use only the local ESM-2 copy

ESM_DIR="${ESM_DIR:-$HOME/models/esm2_150M}"
PAIRS="${PAIRS:-data/kinase_binders.csv}"           # sequence, smiles, protein_name  (experiments/prepare_dta.py)
ZINC="${ZINC:-data/zinc250k.smi}"
RUN="${RUN:-runs/esm150M_staged}"
CACHE="${CACHE:-data/esm2_150M_cache.pt}"

# On requeue, the trap below is not needed: --auto-resume continues each stage from its last.pt.
# (--requeue puts the job back in the queue if the node fails or the job is preempted.)
trap 'echo "time limit near; last.pt is saved after every epoch, resubmit with the same RUN to continue"' USR1

python experiments/run_experiment.py \
    --csv "$PAIRS" --pretrain-smiles "$ZINC" --out "$RUN" \
    --encoder esm --esm-model "$ESM_DIR" --esm-cache "$CACHE" --esm-adapter-layers 0 \
    --d-model 512 --nhead 8 --num-layers 6 \
    --pretrain-epochs 10 --pretrain-batch-size 256 --pretrain-lr 5e-4 \
    --epochs 30 --batch-size 64 --lr 2e-4 --protein-dropout 0.15 \
    --amp bf16 --num-workers 6 --auto-resume \
    --n-eval-proteins 20 --n-samples 300 --device cuda
