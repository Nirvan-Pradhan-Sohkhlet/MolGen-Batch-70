# molgen: protein-conditioned drug-candidate generator

7th-semester minor project: **Generative Molecule / Drug-Candidate Designer**
(sequence-to-compound generation with drug-likeness filtering).

A Transformer encoder-decoder reads a target **protein sequence** and generates
**SMILES** strings for candidate ligands. Generated molecules are validated and filtered
with RDKit (validity, Lipinski rule-of-five, Veber, QED, PAINS, SA score).

```
protein sequence --> [Transformer encoder] --> [Transformer decoder] --> SMILES
                                                                          |
                              RDKit: validity, uniqueness, novelty, Lipinski/Veber/QED/PAINS
```

## Install

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v      # 113 tests, ~4 min on CPU (the ESM-2 tests need `transformers`)
```

## Quick start (synthetic demo: verifies the pipeline only)

```bash
python -m molgen.train --demo --epochs 150 --out runs/demo
python -m molgen.generate --checkpoint runs/demo/best.pt --unconditional --n 50
```

> **The demo data is synthetic.** The ligands are real drugs but the protein sequences are
> random placeholders, so a demo model has no chemical meaning. With only ~33 molecules it
> overfits quickly; the checkpoint picked by validation loss is undertrained, which is why
> its validity rate is low. Use real data for real results.

## Training on real data

The datasets from the project bibliography map onto the code like this:

| Dataset | Role | How to use |
|---|---|---|
| BindingDB, ChEMBL, PDBbind, CrossDocked2020 | (protein, ligand) pairs, the conditional training set | export a table with a protein-sequence column and a SMILES column, then `--data ... --protein-col ... --smiles-col ...` |
| ZINC20 (and other drug-like SMILES lists) | SMILES-only, unconditional pre-training | `--smiles-file zinc_subset.smi` (paired with an empty protein); see **Staged training** |
| QM9 | SMILES-only, but molecules have at most 9 heavy atoms and are not drug-like | not recommended: it biases the model toward tiny molecules; use at most lightly |
| PDB, AlphaFold DB | source of target sequences/structures | extract sequences to FASTA, then `generate --fasta target.fasta` |

```bash
python -m molgen.train \
    --data bindingdb.tsv --sep $'\t' \
    --protein-col "BindingDB Target Chain Sequence" --smiles-col "Ligand SMILES" \
    --epochs 30 --batch-size 64 --out runs/bindingdb
```

Column names differ between exports, so check the header of your file. Cleaning is
automatic: invalid SMILES, salts (largest fragment kept), duplicates, non-letter protein
strings and over-long SMILES are dropped. Proteins longer than `--max-src-len` (default
512) are truncated; SMILES are never truncated.

**Not included:** the code only reads files you provide. It does not download the
datasets, and PDBbind/CrossDocked2020 need their structure files converted into a
sequence+SMILES table first. A pocket-/structure-aware model (using 3D data) would be a
natural extension; this baseline uses sequence only.

## Staged training: pre-train on SMILES, then fine-tune on protein-ligand pairs

A model has two jobs: (1) write *valid, drug-like SMILES*, and (2) pick molecules that suit a
*given protein*. Job 1 needs huge amounts of molecules but no proteins; job 2 needs protein-ligand
pairs, which are scarce (the kinase set below has only about 1,800 distinct ligands). Learning
them together starves job 1, which shows up as very low SMILES validity. So they are decoupled:

```bash
# 0. describe your sources: copy experiments/merge_config.example.json, fix paths and column names
python -m molgen.merge --config merge_config.json --out-dir data/merged \
    --test-frac 0.1 --group-by-name

# 1. pre-train on SMILES only (empty protein): learns SMILES syntax and general chemistry
python -m molgen.train --smiles-file data/merged/smiles_pretrain.smi \
    --vocab data/merged/smiles_vocab.json --max-src-len 512 \
    --epochs 10 --batch-size 128 --out runs/pretrain

# 2. fine-tune on protein-ligand pairs, starting from the stage-1 weights
python -m molgen.train --data data/merged/pairs_train.csv \
    --protein-col sequence --smiles-col smiles \
    --resume-from runs/pretrain/best.pt --protein-dropout 0.15 --val-by-protein \
    --lr 3e-4 --epochs 30 --out runs/finetune
```

What each piece does:

- **`molgen.merge`** reads every source through one JSON config (explicit columns and a binder
  threshold, so Kd, Ki and KIBA scores are not mixed blindly), cleans SMILES and proteins, removes
  duplicate (protein, ligand) pairs across sources, **holds out whole protein groups** as a test
  set, writes `pairs_train.csv`, `pairs_test.csv`, `smiles_pretrain.smi`, one shared
  `smiles_vocab.json` and a `merge_report.json`. Non-numeric activity values (such as ">10000")
  are treated as missing and dropped.
- **Ligand-leakage control (on by default):** every ligand of a held-out protein is removed from
  the training pairs and from the pre-training set, so regenerating a known binder means the model
  produced it rather than recalled it. This can remove a lot of data when ligands are shared across
  proteins (see the kinase result below); `--keep-test-ligands` turns it off for a weaker evaluation.
- **Shared vocabulary:** both stages must use identical token ids. `--resume-from` adopts the
  checkpoint's vocabulary and model size, a conflicting `--vocab` raises an error, and fine-tuning
  pairs containing tokens outside the vocabulary are dropped (with a message).
- **`--protein-dropout P`:** during fine-tuning each example is served with an empty protein with
  probability P (re-drawn every epoch). This keeps the unconditional ability from being forgotten.
- **`--max-unconditional-frac F`:** for single-stage mixed training, caps the share of empty-protein
  pairs so a huge SMILES list cannot drown out the pairs.
- **`--val-by-protein`:** keeps each protein wholly in train or validation, so validation loss
  measures generalisation to unseen proteins.

Limits of the split: proteins are grouped by identical sequence (and, with `--group-by-name`,
by shared base gene name). Homologous proteins with different names and non-identical sequences
(for example paralogs) are **not** detected, so a held-out protein can still resemble a training one.

## ESM-2 protein encoder and cluster (HPC) training

The protein encoder can be **ESM-2** (`--encoder esm`) instead of the Transformer trained from
scratch. ESM-2 is frozen: every protein is embedded once, the embeddings are cached in one file,
and only the SMILES decoder (plus an optional adapter) is trained. This gives the model protein
features learned from ~65M sequences, accepts proteins up to 1022 residues (the from-scratch runs
truncated to 256), and needs only one GPU. Old checkpoints still load unchanged.

```bash
python -m molgen.train --csv data/kinase_binders.csv --protein-col sequence --smiles-col smiles \
    --encoder esm --esm-model facebook/esm2_t30_150M_UR50D --esm-cache data/esm_cache.pt \
    --amp bf16 --grad-accum 2 --num-workers 4 --auto-resume --out runs/esm
```

**What is verified and what is not.** The unit tests (`tests/test_esm.py`) use a *tiny, randomly
initialised* ESM-2 of the same Hugging Face class, because the real weights cannot be downloaded in
the development sandbox. They check tokenisation, padding masks, caching, training, generation,
resume, the protein-use positive/negative controls and bf16 autocast on CPU. **Not yet verified:**
real ESM-2 weights (run `experiments/check_esm.py`), any CUDA/GPU path, and whether ESM-2 features
make the model use the protein. That last point is the research question; read `cond_gap_heldout`
in `eval_summary.json` after a run. See `hpc/README.md` for the cluster steps and SLURM jobs.

## Controls, baselines and seeds

`experiments/run_experiment.py` reports, for every held-out protein, how close the generated
molecules are to its known binders (Tanimoto) for the model **and** for four references: another
protein's molecules (`wrong`), the same model with no protein (`empty`), a no-model baseline that
copies the binders of the most similar training protein (`neighbor`), and random training molecules.
`own_minus_wrong`, `own_minus_empty` and `own_minus_neighbor` in `eval_summary.json` are the gaps that
decide whether protein conditioning adds anything. `--shuffle-proteins` trains a control model on
randomly re-paired data. `experiments/aggregate_seeds.py` turns several runs (different `--seed`)
into mean, standard deviation and a 95% interval, or compares two configurations on the same seeds.
`--smiles-augment P` trains on random SMILES spellings with probability P (off by default: it did not
improve validity in a small CPU test, 6.6% vs 4.0%; treat it as an ablation). See `molgen/baselines.py`
and `hpc/README.md`. These controls have only been exercised on tiny synthetic data so far; the
numbers in the results section above predate them.

## Real-data experiment: DAVIS + KIBA kinase binders (`experiments/`)

BindingDB and ChEMBL could not be downloaded from the sandbox used to build this project,
but DAVIS and KIBA (kinase-inhibitor benchmarks, public on GitHub) could. They are real
protein-ligand measurements, so they were used as the real dataset. For the SMILES-only
pre-training stage, the 249,455-molecule ZINC drug-like subset shipped in the public
`chemical_vae` repository was used (a ZINC subset; **not** ZINC20 itself).

```bash
git clone --depth 1 https://github.com/thinng/GraphDTA                  # source of DAVIS / KIBA
python -I experiments/prepare_dta.py GraphDTA/data data                  # -> data/kinase_binders.csv
git clone --depth 1 https://github.com/aspuru-guzik-group/chemical_vae   # source of the ZINC subset
python -c "import pandas as pd; pd.read_csv('chemical_vae/models/zinc/250k_rndm_zinc_drugs_clean_3.csv', dtype=str)['smiles'].str.strip().to_csv('zinc250k.smi', index=False, header=False)"

# single stage (no pre-training)
python experiments/run_experiment.py --csv data/kinase_binders.csv --epochs 30 --max-src-len 512
# staged: pre-train on ZINC molecules, then fine-tune on the kinase pairs (the run reported below)
python experiments/run_experiment.py --csv data/kinase_binders.csv --out runs/staged \
    --pretrain-smiles zinc250k.smi --pretrain-max 100000 --pretrain-epochs 3 \
    --epochs 5 --max-pairs 6000 --max-src-len 256 --lr 5e-4 --protein-dropout 0.15
# does the trained model use the protein at all?
python -m molgen.diagnostics --checkpoint runs/staged/best.pt --csv heldout_pairs.csv --n 600
```

`prepare_dta.py` keeps binders only (DAVIS: pKd >= 7, i.e. Kd <= 100 nM; KIBA score >= 12.1;
both are thresholds commonly used with these benchmarks) and loads the affinity pickles
with a restricted unpickler that allows only numpy arrays. Result: 27,330 binder pairs,
1,804 distinct ligands, 412 distinct protein sequences.

`run_experiment.py` evaluates on **held-out proteins** (identical sequences and variants with
the same base gene name are grouped and held out together) with two controls: molecules
generated for a *different* held-out protein, and random training molecules. If protein
conditioning helps, molecules generated for a protein should resemble that protein's known
binders more than the "wrong protein" control does. Unless `--keep-test-ligands` is given, every
ligand of a held-out protein is also removed from the training data.

### Results (CPU only, small scale): what works and what does not

| | Run A: single stage | Run B: staged |
|---|---|---|
| Pre-training | none | 100,745 ZINC molecules, 3 epochs, 14 min |
| Fine-tuning pairs | 6,000 (sampled from 24,674) | 4,129 (everything left after ligand-leakage control) |
| Held-out proteins in the split | 44 | 41 (split code was rewritten, so the sets differ) |
| Test ligands removed from training | no | yes |
| Max protein length fed to the model | 512 | 256 |
| **SMILES validity** (T=0.8, top-k 20) | about 1% | **26.9%** (stage 1 alone, unconditional: 40.3%) |
| Uniqueness / drug-like / mean QED of valid molecules | too few valid to interpret | 0.92 / 0.93 / 0.70 |
| Novelty vs all training + pre-training molecules | n/a | 0.83 |
| Tanimoto to the protein's known binders: own / wrong protein / random molecules | n/a | 0.311 / 0.312 / 0.204 |
| Known binders regenerated exactly (recovery) | 0 | 0 |

Run A and Run B are **not a controlled comparison** (held-out sets, data size, sequence length and
leakage control all differ), so the improvement cannot be attributed to pre-training alone. It is,
however, a very large change in the quantity pre-training is meant to fix.

1. **Pre-training fixed most of the SMILES-syntax problem.** Validity went from about 1% to 27 to
   40% after 14 CPU-minutes. It is still low: more pre-training (more epochs, more molecules, a GPU)
   is needed before the outputs are usable.
2. **Fine-tuning lowered validity** (40.3% unconditional after stage 1 vs 26.9% after stage 2, same
   sampling settings). The cause was not investigated; narrow, small fine-tuning data is one candidate.
3. **The model does not use the protein.** `molgen.diagnostics` gives a loss of 0.970 / 0.970 / 0.969
   with the own / a wrong / an empty protein on held-out proteins, and 0.872 / 0.872 / 0.872 on
   proteins it trained on. Generation is therefore effectively unconditional, and the own-vs-wrong
   comparison above (0.311 vs 0.312) is a null result. Generated molecules do resemble kinase
   inhibitors in general (0.31 vs 0.20 for random molecules), but not any particular target's.
4. **The code path itself is verified**: on the synthetic demo the same diagnostic finds a gap above 0.5
   (positive control) and about 0 for a model that never saw a protein (negative control); both are
   unit tests. So this is a data/training problem, not evidence of a coding bug.
5. **The strict leakage control is expensive on this data**: it removed 20,575 of 24,674 training
   pairs (83%), because the same inhibitors bind many kinases. Only 199 training proteins remained.

Untested hypotheses for why conditioning was not learned: very few training proteins after the
leakage control; kinase inhibitors are shared across kinases so the protein adds little information
about the ligand; 5 epochs is too short for the cross-attention to start using the encoder; proteins are
truncated to 256 residues (median kinase here is 706), so the catalytic domain is often cut off; and the
model is small. Next steps, in order: rerun on a GPU with longer fine-tuning, feed the kinase domain only,
and run `molgen.diagnostics` first, because if the gap stays near 0 no downstream metric means anything.
**No claim about protein-specific generation can be made from these runs.** Raw results are in
`experiments/results/`.

### Example molecules (`experiments/results/molecule_grid/`)

`experiments/make_molecule_grid.py` draws a grid of generated molecules from the staged model for
use on slides: `generated_molecules_grid.png`, the SMILES and properties in
`generated_molecules_grid.csv`, and the counts after each filtering stage in
`generated_molecules_grid_stats.json`. What the grid shows:

- **It is a selection, not a random sample.** From 900 samples (300 for each of three held-out
  kinases: TYRO3, LTK, LCK), 147 were distinct and valid, 130 were absent from the training and
  pre-training sets (exact match only, so "novel" does not mean structurally dissimilar), 123 were
  drug-like, and 104 passed a ring-sanity screen. The 12 shown are the highest-QED of those,
  skipping near-duplicates (Tanimoto >= 0.5).
- **The ring screen is now part of the pipeline** (`molgen.chem.ring_sane`, a `ring_sane` column in the
  candidate table, and a default `require_ring_sane=True` in `is_drug_like`; use `--no-ring-filter` in
  `molgen.generate` or `require_ring_sane=False` to switch it off). Drug-likeness rates in the results
  table above were measured before it existed, so they can only stay equal or drop if recomputed.
- **The ring screen was added after inspecting a first version** that contained chemically odd rings
  (four-membered aromatic rings, an eight-membered ring drawn as aromatic, cyclobutadiene). RDKit
  accepts them as valid and QED does not penalise them, so validity and QED alone do not guarantee
  sensible chemistry. The screen is coarse; it is not a stability or synthesis check.
- **Not target-specific.** The three kinases gave heavily overlapping molecules (26 to 27 shared
  between each pair, of 61 to 72 distinct per kinase), which is consistent with the diagnostic result
  that the model does not use the protein (the shared random seed contributes to the overlap, so this is a
  consistency check rather than independent proof).

## Generating candidates

```bash
python -m molgen.generate --checkpoint runs/bindingdb/best.pt \
    --fasta target.fasta --n 500 --temperature 0.9 --top-k 30 --out candidates.csv
```

Prints validity / uniqueness / novelty / drug-likeness / mean QED and writes an annotated
CSV (sorted by QED). Novelty is measured against `train_smiles.txt`, which training saves
next to the checkpoint.

## Layout

| File | Purpose |
|---|---|
| `molgen/tokenizer.py` | regex SMILES tokenizer, amino-acid tokenizer, `Vocab` |
| `molgen/chem.py` | RDKit validity, canonicalisation, properties, filters, metrics |
| `molgen/data.py` | readers (CSV/TSV, SMILES-only, FASTA), cleaning, datasets, protein dropout, mixing, protein-level split |
| `molgen/model.py` | Transformer encoder-decoder with top-k / temperature sampling |
| `molgen/train.py` | training CLI: single run or staged pre-train / fine-tune (`--resume-from`), AdamW, warmup+cosine |
| `molgen/merge.py` | merge sources, dedupe, protein-level split, ligand-leakage control, shared vocabulary |
| `molgen/generate.py` | generation CLI and candidate table |
| `molgen/diagnostics.py` | checks whether a trained model uses the protein (own vs wrong vs empty protein loss) |
| `molgen/demo_data.py` | synthetic smoke-test data |
| `experiments/prepare_dta.py` | DAVIS/KIBA affinity pickles to a binder table (restricted unpickler) |
| `experiments/run_experiment.py` | train (optionally staged) and evaluate on held-out proteins with controls |
| `molgen/protein_encoder.py` | ESM-2 tokenisation, embedder, embedding cache, `ProteinBatch`; `python -m molgen.protein_encoder` builds a cache |
| `molgen/baselines.py` | k-mer protein similarity, neighbour-copy baseline, shuffled-protein control |
| `experiments/aggregate_seeds.py` | mean / SD / 95% interval across seeds; paired comparison of two configurations |
| `experiments/download_esm.py`, `experiments/check_esm.py` | download ESM-2 on a login node; verify the real weights |
| `hpc/` | cluster setup script, SLURM jobs and guide (`hpc/README.md`) |
| `molgen/chem.py` (`ring_sane`) | coarse ring screen used by the drug-likeness filter |
| `experiments/draw_grid_from_csv.py` | draws a grid from the CSV that `molgen.generate` writes (no training data needed); for live demos |
| `experiments/make_molecule_grid.py` | draws a labelled grid of generated molecules (valid, novel, drug-like, ring-sane, diverse top-QED) for slides |
| `experiments/merge_config.example.json` | template config for `molgen.merge` (placeholders, check column names) |
| `tests/test_pipeline.py`, `tests/test_staged.py`, `tests/test_esm.py`, `tests/test_eval.py` | unit and end-to-end tests (core pipeline; staged pipeline and merge tool; ESM-2 encoder and cluster features; augmentation, baselines, seed aggregation) |

## Limitations to state honestly in the report

- Sequence-only conditioning, with no binding-pocket or 3D information.
- Validity/novelty/QED measure *molecular plausibility*, **not binding affinity**.
  Generated molecules are hypotheses that would need docking and wet-lab validation.
- Quality depends entirely on the amount and quality of the training pairs.
- **In the experiments run so far, the trained model did not use the protein** (see the results
  section and `molgen.diagnostics`), so protein-specific generation is not demonstrated.
- The ESM-2 encoder is implemented and tested on a tiny random ESM-2 only; no result with real ESM-2
  weights exists yet (see the ESM-2 section above).
- Held-out proteins can still be paralogs of training proteins; only identical sequences and
  shared gene names are grouped.
