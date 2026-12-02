#!/bin/bash
# Build the ESM-2 embedding cache ONCE, before submitting several training jobs (seed arrays, controls),
# so that they all load it instead of each embedding the proteins and racing to write the same file.
#SBATCH --job-name=molgen-embed
#SBATCH --partition=gpu            # <- site specific
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load python/3.11 cuda/12.1    # <- same modules as in setup_env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m molgen.protein_encoder --csv "${PAIRS:-data/kinase_binders.csv}" --protein-col sequence \
    --esm-model "${ESM_DIR:-$HOME/models/esm2_150M}" --out "${CACHE:-data/esm2_150M_cache.pt}" --device cuda
