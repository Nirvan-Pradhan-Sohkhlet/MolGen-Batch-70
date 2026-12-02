# Training molgen with ESM-2 on an HPC cluster

The protein encoder can be **ESM-2** (a pretrained protein language model) instead of the small
Transformer trained from scratch (`--encoder esm`). ESM-2 is **frozen**: each protein is embedded
once, the embeddings are cached in one file, and training updates only the SMILES decoder (plus an
optional adapter). So ESM-2 itself never runs during training, one GPU is enough, and the checkpoint
(`best.pt`) stays small (tens of MB) and does not contain ESM-2.

## What changed in the code

| File | Change |
| --- | --- |
| `molgen/protein_encoder.py` (new) | ESM-2 tokenisation, `EsmEmbedder`, `ProteinCache`, `ProteinBatch`; `python -m molgen.protein_encoder` pre-computes a cache |
| `molgen/model.py` | `encoder_type="esm"`: LayerNorm+Linear projection of ESM-2 features, learned vector for an empty protein, optional adapter layers (`num_encoder_layers`) |
| `molgen/data.py` | `PairDataset(protein_cache=...)`, collate returns a `ProteinBatch`, `source_batch()` |
| `molgen/train.py` | `--encoder`, `--esm-*`, `--amp`, `--grad-accum`, `--num-workers`, `--auto-resume` (writes `last.pt` every epoch) |
| `molgen/generate.py`, `molgen/diagnostics.py` | work with ESM-2 checkpoints (`--esm-model`, `--esm-cache`) |
| `experiments/run_experiment.py` | same flags, and now also runs the protein-use diagnostic (`conditioning_check.json`) |
| `experiments/download_esm.py`, `experiments/check_esm.py` | download ESM-2 on the login node; verify the real weights |
| `hpc/` | setup script and SLURM jobs (templates: edit partition, modules and paths for your cluster) |

Old checkpoints (from-scratch encoder) still load and work unchanged.

## Steps

1. **Login node (internet):** copy the project there, then `bash hpc/setup_env.sh`. It creates a
   virtual environment, installs PyTorch (edit the CUDA version to match the cluster) and the
   requirements, and downloads ESM-2 to `~/models/esm2_150M`.
2. **Get the data on the login node.** `python experiments/prepare_dta.py ...` (DAVIS/KIBA) and the
   ZINC subset file need internet, so produce `data/kinase_binders.csv` and `data/zinc250k.smi`
   here, then they are visible to the compute nodes.
3. **Run the tests** once: `python -m unittest discover -s tests`.
4. **Check the real ESM-2 weights on a GPU node:** `sbatch hpc/check_esm.sbatch`. The unit tests use a
   tiny random ESM-2, so only this job checks the real weights (tokenizer equals the official one,
   finite float16 embeddings, correct padding). Read `logs/molgen-check-*.out`; it must end with
   `ALL CHECKS PASSED`.
5. **Train:** `sbatch hpc/train_esm.sbatch`. Override paths with environment variables, for example
   `RUN=runs/esm650M ESM_DIR=$HOME/models/esm2_650M sbatch hpc/train_esm.sbatch`.
6. **Read the result:** `runs/<name>/eval_summary.json` and `conditioning_check.json`. The number
   that decides whether the project's central question is answered is `cond_gap_heldout` in
   `eval_summary.json` (loss with a wrong protein minus loss with the right one). The CPU run with
   the from-scratch encoder gave 0.0002. A gap clearly above 0.05 means the model uses the protein.

## Preparing the real datasets (do all of this on the login node)

Compute nodes are usually offline and the big files are slow to move, so download and prepare
everything first, then point the jobs at the result.

| Dataset | Use it for | How |
|---|---|---|
| DAVIS / KIBA | protein-ligand pairs (already done) | `experiments/prepare_dta.py` -> `data/kinase_binders.csv` |
| BindingDB | protein-ligand pairs, ~1M rows | download `BindingDB_All.tsv` from bindingdb.org, then put it in the merge config (see `experiments/merge_config.hpc.example.json`) |
| ChEMBL | protein-ligand pairs | download the SQLite dump, then `python experiments/prepare_chembl.py --db chembl_XX/chembl_XX.db --out data/chembl_pairs.csv` |
| ZINC (250k or a ZINC20 subset) | SMILES-only pre-training | a `.smi` file, `kind: "smiles"` in the config |
| PDBbind | small, high quality pairs | needs its own prep script (needs a look at your download's files) |
| CrossDocked2020 | 3D docked poses | not used: the model is sequence-based and has no use for poses |
| PDB / AlphaFold DB | protein structures, no ligand labels | not used by this model |
| QM9 | tiny molecules (<=9 heavy atoms) | do not use for pre-training, it would pull generation toward unlike drugs |

Build the merged train/test files:

```
head -1 data/BindingDB_All.tsv | tr '\t' '\n' | head -60      # check the real column names
python experiments/make_protein_clusters.py --csv data/all_pairs_for_clustering.csv --out data/protein_clusters.csv
python -m molgen.merge --config merge_config.json --out-dir data/merged --test-frac 0.1 \
    --group-by-name --cluster-file data/protein_clusters.csv --max-per-protein 500
```

Why the two extra flags matter with big databases: **`--cluster-file`** keeps whole clusters of
similar proteins (mutants, orthologs) on one side of the split, otherwise a held-out protein has a
near-identical twin in training and the results are inflated. **`--max-per-protein`** stops a few
ligand-rich targets from dominating training. Read `data/merged/merge_report.json` afterwards:
it lists rows read, kept and dropped per source, proteins without a cluster, and the pairs removed
by the cap. To make the cluster input, concatenate the `sequence` columns of the sources (a short
`pandas` one-liner is enough); MMseqs2 is installed with `conda install -c bioconda mmseqs2`, and
without it the script falls back to a rough k-mer method.

Then train on the merged files:
`--train-csv data/merged/pairs_train.csv --test-csv data/merged/pairs_test.csv --pretrain-smiles data/merged/smiles_pretrain.smi`.

## Controls, baselines and several seeds (what makes the result believable)

One run on one random split proves little. Every `run_experiment.py` run now also reports, next to
the model (`eval_per_protein.csv`, `eval_summary.json`):

| Column | Meaning |
| --- | --- |
| `own_tanimoto` | molecules generated for the held-out protein, closeness to its known binders |
| `wrong_tanimoto`, `empty_tanimoto` | the same, but generated for another protein / with no protein |
| `neighbor_tanimoto` | no model: copy known binders of the most similar training protein |
| `random_tanimoto` | random training molecules |
| `own_minus_wrong`, `own_minus_empty`, `own_minus_neighbor` | the gaps that matter; positive = conditioning helps |
| `cond_gap_heldout`, `cond_gap_train` | loss-based protein-use diagnostic (see above) |

Claims to make only if the numbers support them: *the model uses the protein* needs
`own_minus_wrong` and `own_minus_empty` clearly above 0; *it adds value over lookup* needs
`own_minus_neighbor` above 0 (kinases are similar, so the neighbour baseline can be strong).

Run several seeds and the controls as SLURM job arrays (each seed also changes which proteins are
held out). Build the embedding cache once first so the array tasks do not race to write it:

```bash
sbatch hpc/embed_cache.sbatch                                        # once
sbatch hpc/train_seeds.sbatch                                        # main model, seeds 0-2
TAG=scratch        EXTRA_ARGS="--encoder scratch"      sbatch hpc/train_seeds.sbatch   # old encoder
TAG=esm_shuffled   EXTRA_ARGS="--shuffle-proteins"     sbatch hpc/train_seeds.sbatch   # control
TAG=esm_adapter1   EXTRA_ARGS="--esm-adapter-layers 1" sbatch hpc/train_seeds.sbatch   # ablation

python experiments/aggregate_seeds.py "runs/esm150M_seed*" --out results/esm150M
python experiments/aggregate_seeds.py "runs/esm150M_seed*" --vs "runs/scratch_seed*" --out results/esm_vs_scratch
python experiments/aggregate_seeds.py "runs/esm150M_seed*" --vs "runs/esm_shuffled_seed*" --out results/real_vs_shuffled
```

`--shuffle-proteins` trains on randomly re-paired protein-ligand data. On **held-out** proteins it
must show no protein-use gap; the real model should beat it. (Its *training* gap can be positive,
because a model can memorise shuffled pairs; compare held-out numbers.) With 3 seeds the 95% interval
is wide (about 2.5x the standard deviation): report it, and only claim a difference whose interval
excludes 0 and that has the same sign in every seed.

## Better validity: more pre-training data, and randomized SMILES as an ablation

- `--smiles-augment P` shows each training molecule as a random spelling (different atom order) with
  probability P; evaluation and novelty checks still use canonical SMILES. It is **off by default
  because it did not help in the one test we could run**: on a small CPU pre-training (10.8k molecules,
  6 epochs, 1,000 unconditional samples at temperature 1.0) validity was 6.6% without it and 4.0% with
  P=0.5 (`experiments/results/smiles_augmentation_cpu_test/`). That model is badly undertrained, so
  this says little about GPU-scale training, where the technique is reported to help. Test it with the
  `esm150M_aug` array job and keep it only if `validity` improves across seeds.
- Stage 1 used only ZINC-250k. For a stronger SMILES prior, pre-train on a larger drug-like set, for
  example the GuacaMol training set (derived from ChEMBL, over a million molecules). Download it on the
  login node from [figshare](https://ndownloader.figshare.com/files/13612760) (md5
  `05ad85d871958a05c02ab51a4fde8530`, per the [GuacaMol PyPI page](https://pypi.org/project/guacamol)),
  save it as `data/guacamol_train.smi`, and run with `ZINC=data/guacamol_train.smi`
  (use `--pretrain-max N` in `run_experiment.py` to subsample). Check the licence before redistributing it.
  Time for a full pass has not been measured here.

## Settings that matter

- **`--esm-adapter-layers`** (default 0). Optional trainable Transformer layers over the ESM-2
  features. Memory and time grow with batch size x protein length squared: in a CPU test one layer
  used 3x the memory and 2.5x the time of none. Try 0, then 1 or 2 as an ablation.
- **Proteins longer than 1022 residues** are truncated (ESM-2's limit). The median kinase is about
  706 residues, so most fit; the earlier from-scratch runs truncated to 256.
- **`--amp bf16`** on A100/H100; use `fp16` on older GPUs (V100, T4). Untested on a GPU so far.
- **`--grad-accum N`** multiplies the effective batch size without more GPU memory.
- **`--auto-resume`** continues from `<out>/last.pt` after a time-limit kill or requeue. Resubmit the
  same command with the same `--out`.
- **Embedding cache:** `data/esm2_150M_cache.pt`, built on first use (a few minutes on a GPU for a
  few hundred proteins). Memory: about `n_proteins x 700 residues x hidden x 2 bytes` (for 10,000
  proteins with the 150M model that is about 9 GB; use the cache once per run, and shrink the
  protein set or use the kinase domain only if it is too big).
- **No multi-GPU (DDP) support.** The decoder is small and ESM-2 is cached, so one GPU keeps up;
  ask first if you need it.

## Using a trained model

```bash
python -m molgen.generate --checkpoint runs/esm150M_staged/best.pt --fasta target.fasta \
    --esm-model $HOME/models/esm2_150M --n 200 --temperature 0.8 --top-k 20 --out candidates.csv
python -m molgen.diagnostics --checkpoint runs/esm150M_staged/best.pt --csv data/kinase_binders.csv \
    --esm-model $HOME/models/esm2_150M --n 600
```
