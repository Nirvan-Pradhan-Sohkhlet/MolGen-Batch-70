"""Generate drug-like candidate molecules for a target protein sequence.

Example::

    python -m molgen.generate --checkpoint runs/demo/best.pt \\
        --protein MKTAYIAKQRQISFVKSHFSRQ --n 200 --temperature 0.9 --top-k 20 \\
        --out candidates.csv
"""
from __future__ import annotations

import argparse
import os
from typing import List, Optional, Set, Tuple

import pandas as pd
import torch

from .chem import evaluate_smiles, generation_metrics, is_drug_like
from .data import NULL_PROTEIN, read_fasta_sequence, source_batch
from .model import ModelConfig, ProteinToSmilesTransformer
from .tokenizer import Vocab


def load_checkpoint(path: str, device: str = "cpu") -> Tuple[ProteinToSmilesTransformer, Vocab, Vocab]:
    """Returns (model in eval mode, protein vocab, smiles vocab)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = ProteinToSmilesTransformer(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, Vocab.protein(), Vocab(ckpt["smiles_vocab"])


def sample_smiles(
    model: ProteinToSmilesTransformer,
    protein_vocab: Vocab,
    smiles_vocab: Vocab,
    protein: str,
    n: int,
    temperature: float = 1.0,
    top_k: int = 0,
    batch_size: int = 64,
    seed: Optional[int] = None,
    esm_model: Optional[str] = None,
    esm_cache_path: Optional[str] = None,
) -> List[str]:
    """Sample `n` raw (unvalidated) SMILES strings for one protein sequence.

    For an ESM-2 checkpoint the protein is embedded with ESM-2 first (once per process: the
    embedding is cached). `esm_model` overrides the ESM-2 location stored in the checkpoint
    (for example a local directory on a cluster node without internet); `esm_cache_path` is an
    optional embedding cache file."""
    device = next(model.parameters()).device
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

    out: List[str] = []
    remaining = n
    while remaining > 0:
        b = min(batch_size, remaining)
        src = source_batch(model.cfg, protein_vocab, [protein] * b, device, esm_model, esm_cache_path)
        ids = model.generate(src, temperature=temperature, top_k=top_k, generator=gen)
        for row in ids.tolist():
            out.append("".join(smiles_vocab.decode(row[1:])))  # row[0] is BOS
        remaining -= b
    return out


def load_reference(path: str) -> Set[str]:
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def build_candidate_table(
    raw_smiles: List[str],
    reference: Optional[Set[str]] = None,
    **filter_kwargs,
) -> pd.DataFrame:
    """Validate, deduplicate and annotate generated SMILES. Rows are sorted by QED."""
    rows = []
    seen: Set[str] = set()
    for s in raw_smiles:
        ev = evaluate_smiles(s)
        if ev is None or ev["smiles"] in seen:
            continue
        seen.add(ev["smiles"])  # type: ignore[arg-type]
        ev["drug_like"] = is_drug_like(ev, **filter_kwargs)
        ev["novel"] = (ev["smiles"] not in reference) if reference else None
        rows.append(ev)
    cols = [
        "smiles", "drug_like", "novel", "qed", "sa_score", "mol_wt", "logp", "hbd", "hba",
        "tpsa", "rot_bonds", "lipinski_violations", "veber_ok", "pains", "ring_sane",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols].sort_values("qed", ascending=False).reset_index(drop=True)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate candidate molecules for a protein")
    p.add_argument("--checkpoint", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--protein", help="amino-acid sequence (one-letter codes)")
    g.add_argument("--fasta", help="FASTA file (first record is used)")
    g.add_argument("--unconditional", action="store_true", help="no target protein (null condition)")
    p.add_argument("--n", type=int, default=100, help="number of samples to draw")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-qed", type=float, default=0.3)
    p.add_argument("--allow-pains", action="store_true")
    p.add_argument("--no-ring-filter", action="store_true",
                   help="do not reject chemically odd rings (ring_sane); default is to reject them")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--esm-model", help="ESM-2 location (Hugging Face id or local directory); default: the "
                                       "one stored in the checkpoint. Only used for ESM-2 checkpoints")
    p.add_argument("--esm-cache", help="protein embedding cache file (ESM-2 checkpoints only)")
    p.add_argument("--reference", help="training SMILES file for novelty (default: train_smiles.txt "
                                       "next to the checkpoint)")
    p.add_argument("--out", default="candidates.csv")
    args = p.parse_args(argv)
    if args.n < 1:
        p.error("--n must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    model, protein_vocab, smiles_vocab = load_checkpoint(args.checkpoint, args.device)

    if args.unconditional:
        protein = NULL_PROTEIN
    elif args.fasta:
        protein = read_fasta_sequence(args.fasta)
    else:
        protein = args.protein
    if not args.unconditional and not protein.strip():
        raise SystemExit("Empty protein sequence")

    raw = sample_smiles(
        model, protein_vocab, smiles_vocab, protein, args.n,
        temperature=args.temperature, top_k=args.top_k,
        batch_size=args.batch_size, seed=args.seed,
        esm_model=args.esm_model, esm_cache_path=args.esm_cache,
    )
    ref_path = args.reference or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "train_smiles.txt")
    reference = load_reference(ref_path)
    filt = dict(min_qed=args.min_qed, allow_pains=args.allow_pains,
                require_ring_sane=not args.no_ring_filter)

    metrics = generation_metrics(raw, reference or None, **filt)
    table = build_candidate_table(raw, reference or None, **filt)
    table.to_csv(args.out, index=False)

    print(f"sampled {len(raw)} strings -> {len(table)} unique valid molecules")
    for k in ("validity", "uniqueness", "novelty", "drug_like", "mean_qed"):
        print(f"  {k:<11} {metrics[k]:.3f}")
    print(f"saved annotated candidates to {args.out}")


if __name__ == "__main__":
    main()
