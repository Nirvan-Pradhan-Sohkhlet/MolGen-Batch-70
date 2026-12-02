"""Does the model actually use the protein? A direct, cheap check.

For a set of known (protein, ligand) pairs, compute the model's mean per-token loss on the
true SMILES when it is given (a) the pair's own protein, (b) a different, randomly drawn
protein, (c) an empty protein. If the model uses the protein, loss(own) is clearly lower
than loss(wrong) and loss(empty). If all three are equal, the model is generating without
regard to the target, whatever the generation metrics look like.

Run on proteins the model was trained on first (conditioning that cannot even be learned on
training proteins will not appear on held-out ones), then on held-out proteins.

    python -m molgen.diagnostics --checkpoint runs/finetune/best.pt \\
        --csv data/merged/pairs_test.csv --protein-col sequence --smiles-col smiles --n 600
"""
from __future__ import annotations

import argparse
import random
from typing import Dict, List, Optional, Sequence

import torch.nn as nn
from torch.utils.data import DataLoader

from .data import Pair, PairDataset, clean_pairs, collate, filter_in_vocab, read_pairs_csv
from .generate import load_checkpoint
from .model import ProteinToSmilesTransformer
from .protein_encoder import ensure_cache
from .tokenizer import PAD_ID, Vocab
from .train import run_epoch


def conditioning_losses(
    model: ProteinToSmilesTransformer,
    protein_vocab: Vocab,
    smiles_vocab: Vocab,
    pairs: Sequence[Pair],
    batch_size: int = 64,
    seed: int = 0,
    esm_model: Optional[str] = None,
    esm_cache_path: Optional[str] = None,
) -> Dict[str, float]:
    """Mean per-token cross-entropy of the true SMILES under three protein conditions.
    Returns own / wrong / empty losses, `gap` = wrong - own, and the pair count used."""
    device = next(model.parameters()).device
    pairs = clean_pairs([p for p in pairs if p.protein], max_smiles_tokens=model.cfg.max_tgt_len - 2)
    pairs, _ = filter_in_vocab(pairs, smiles_vocab)
    proteins = sorted({p.protein for p in pairs})
    if len(proteins) < 2:
        raise ValueError("need pairs from at least 2 distinct proteins to build the wrong-protein control")

    rng = random.Random(seed)
    wrong: List[Pair] = []
    for p in pairs:
        other = rng.choice([x for x in proteins if x != p.protein])
        wrong.append(Pair(other, p.smiles))
    variants = {
        "own": list(pairs),
        "wrong": wrong,
        "empty": [Pair("", p.smiles) for p in pairs],
    }
    cache = None
    if model.cfg.encoder_type == "esm":
        name = esm_model or model.cfg.esm_name
        cache = ensure_cache(name, proteins, esm_cache_path, str(device), verbose=False)
        if cache.hidden != model.cfg.esm_dim:
            raise ValueError(f"ESM-2 model {name!r} has hidden size {cache.hidden}, but the checkpoint "
                             f"was trained with hidden size {model.cfg.esm_dim}")
    crit = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    out: Dict[str, float] = {}
    for name, q in variants.items():
        ds = PairDataset(q, protein_vocab, smiles_vocab, model.cfg.max_src_len, model.cfg.max_tgt_len,
                         protein_cache=cache)
        out[name] = run_epoch(model, DataLoader(ds, batch_size=batch_size, collate_fn=collate), crit, device)
    out["gap"] = out["wrong"] - out["own"]
    out["n_pairs"] = float(len(pairs))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Check whether a trained model uses the protein")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--protein-col", default="sequence")
    p.add_argument("--smiles-col", default="smiles")
    p.add_argument("--sep", default=",")
    p.add_argument("--n", type=int, default=600, help="number of pairs to sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--esm-model", help="ESM-2 location for ESM-2 checkpoints (default: the one stored in it)")
    p.add_argument("--esm-cache", help="protein embedding cache file (ESM-2 checkpoints only)")
    args = p.parse_args(argv)

    model, pv, sv = load_checkpoint(args.checkpoint, args.device)
    pairs = read_pairs_csv(args.csv, args.protein_col, args.smiles_col, args.sep)
    random.Random(args.seed).shuffle(pairs)
    r = conditioning_losses(model, pv, sv, pairs[: args.n], seed=args.seed,
                            esm_model=args.esm_model, esm_cache_path=args.esm_cache)
    print(f"{int(r['n_pairs'])} pairs: loss with own protein {r['own']:.4f} | "
          f"wrong protein {r['wrong']:.4f} | empty protein {r['empty']:.4f} | gap (wrong-own) {r['gap']:.4f}")
    verdict = "USES the protein" if r["gap"] > 0.05 else "does NOT appear to use the protein"
    print(f"=> the model {verdict} (a gap near 0 means generation ignores the target)")


if __name__ == "__main__":
    main()
