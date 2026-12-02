#!/bin/bash
#SBATCH --job-name=molgen-check
#SBATCH --partition=gpu            # <- site specific
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load python/3.11 cuda/12.1    # <- same modules as in setup_env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi
python experiments/check_esm.py --esm-model "$HOME/models/esm2_150M" --device cuda
