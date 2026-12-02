single_stage_cpu/ : first real-data run (kinase pairs only, no pre-training). 5 epochs, 6,000 pairs,
                    max_src_len 512, random 44 held-out proteins, test ligands NOT removed from training.
staged_cpu/       : staged run (100k ZINC molecules pre-training, then kinase fine-tuning), test ligands
                    removed from training, max_src_len 256, 41 held-out proteins (different split code).
The two runs are NOT a controlled comparison: held-out sets, data size, sequence length and leakage control differ.

molecule_grid/    : example generated molecules from the staged model (see the README section "Example molecules").
                    generated_molecules_grid.png / .csv / _stats.json, produced by experiments/make_molecule_grid.py
                    (3 held-out kinases x 300 samples; a selection of high-QED, diverse, novel, drug-like, ring-sane
                    molecules, NOT a random sample, and not target-specific).
The trained checkpoints (best.pt) are not included in this archive; rerun the experiment to regenerate them.
