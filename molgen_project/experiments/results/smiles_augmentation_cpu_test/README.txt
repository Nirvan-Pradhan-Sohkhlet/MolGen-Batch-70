Does randomized-SMILES augmentation raise validity? A small CPU test (one seed, one run per arm).

Setup (identical for both arms except --smiles-augment): first 12,000 molecules of the ZINC-250k
subset (10,800 train / 1,200 validation), unconditional pre-training, 2-layer Transformer with
d_model 128 (1.47M parameters), 6 epochs, batch 128, lr 1e-3, seed 0. Then 1,000 unconditional
samples at temperature 1.0 with no top-k, seed 1.

                       validity   unique valid   novelty   drug-like   mean QED
  augment 0.0            6.6%         66          1.00       0.68        0.70
  augment 0.5            4.0%         40          1.00       0.60        0.70

Result: no improvement; validity was lower with augmentation. Both models are badly undertrained
(6 epochs on 10.8k molecules), so this does not show what happens at GPU scale. The augmented
model's validation loss (1.14 vs 1.08) is measured on canonical SMILES and is not comparable.
One seed only: the gap (66 vs 40 valid of 1,000) is larger than sampling noise but not a replicated
result. Files: *_training.txt (loss per epoch) and *_generation.txt (metrics).
