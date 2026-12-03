#!/bin/bash
# One-time setup on the cluster LOGIN node (needs internet). Edit the module lines for your site.
set -euo pipefail

# module load python/3.11 cuda/12.1        # <- site specific; ask the HPC admins or run `module avail`

cd "$(dirname "$0")/.."
python3 -m virtualenv .venv
source .venv/bin/activate
pip install --upgrade pip

# PyTorch with CUDA: use the command from https://pytorch.org/get-started/locally/ that matches the
# cluster's CUDA version, for example (CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Download ESM-2 once, here, because GPU nodes usually have no internet access.
# 150M parameters is a good first choice; use esm2_t33_650M_UR50D (hidden size 1280) for more capacity.
mkdir -p "$HOME/models"
python experiments/download_esm.py --model facebook/esm2_t30_150M_UR50D --out "$HOME/models/esm2_150M"

echo
echo "Setup done. Next: run  python -m unittest discover -s tests  (a few minutes on the login node)"
echo "and then submit hpc/check_esm.sbatch, which verifies the real ESM-2 weights on a GPU node."
