
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from .chem import clean_smiles
from .tokenizer import (
    PAD_ID,
    Vocab,
    tokenize_protein,
    tokenize_smiles,
)

NULL_PROTEIN = ""  # source sequence for unconditional (SMILES-only) examples


@dataclass(frozen=True)
class Pair:
    protein: str
    smiles: str


# --------------------------------------------------------------------------- loading
def read_pairs_csv(
    path: str,
    protein_col: str,
    smiles_col: str,
    sep: str = ",",
    limit: Optional[int] = None,
) -> List[Pair]:
    """Read (protein, SMILES) pairs from a delimited text file.

    Column names differ between sources (BindingDB, ChEMBL exports, PDBbind-derived
    tables ...), so they are explicit arguments rather than guessed.
    """
    df = pd.read_csv(
        path,
        sep=sep,
        usecols=[protein_col, smiles_col],
        dtype=str,
        nrows=limit,
        low_memory=False,
    )
    df = df.dropna()
    return [Pair(p.strip(), s.strip()) for p, s in zip(df[protein_col], df[smiles_col])]


def read_smiles_only(path: str, limit: Optional[int] = None) -> List[Pair]:
    """Read a SMILES-only file (.smi / .txt / one-column csv): the first
    whitespace/comma separated token on each line is taken as the SMILES. Header lines
    simply fail validation later and are dropped."""
    pairs: List[Pair] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            token = line.replace(",", " ").split()[0]
            pairs.append(Pair(NULL_PROTEIN, token))
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def read_fasta_sequence(path: str) -> str:
    """Return the first sequence of a FASTA file (header lines starting with '>' skipped)."""
    seq: List[str] = []
    started = False
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if started:
                    break
                started = True
                continue
            if line:
                started = True
                seq.append(line)
    return "".join(seq)


# -------------------------------------------------------------------------- cleaning
def clean_pairs(
    pairs: Sequence[Pair],
    max_smiles_tokens: int = 100,
    max_protein_len: Optional[int] = None,
) -> List[Pair]:
    """Canonicalise SMILES (largest fragment), drop invalid / over-long entries,
    remove duplicate pairs. SMILES are never truncated, because a truncated SMILES is
    almost always an invalid molecule."""
    seen = set()
    out: List[Pair] = []
    for p in pairs:
        smi = clean_smiles(p.smiles)
        if smi is None:
            continue
        try:
            n_tokens = len(tokenize_smiles(smi))
        except ValueError:
            continue
        if n_tokens > max_smiles_tokens:
            continue
        protein = p.protein.strip().upper()
        if protein and not protein.isalpha():
            continue
        if max_protein_len is not None and len(protein) > max_protein_len:
            continue
        key = (protein, smi)
        if key in seen:
            continue
        seen.add(key)
        out.append(Pair(protein, smi))
    return out


def _random_split(
    pairs: Sequence[Pair], val_frac: float, rng: random.Random
) -> Tuple[List[Pair], List[Pair]]:
    pairs = list(pairs)
    rng.shuffle(pairs)
    if len(pairs) < 10 or val_frac <= 0:
        return pairs, []
    n_val = min(max(1, int(round(len(pairs) * val_frac))), len(pairs) - 1)
    return pairs[n_val:], pairs[:n_val]


def split_pairs(
    pairs: Sequence[Pair],
    val_frac: float = 0.1,
    seed: int = 0,
    by_protein: bool = False,
) -> Tuple[List[Pair], List[Pair]]:
    """Train/validation split. With fewer than 10 pairs no validation set is made.

    by_protein=True keeps every protein entirely on one side, so validation loss measures
    generalisation to unseen proteins. Unconditional (empty-protein) pairs are split
    randomly. At least one protein always stays in the training side."""
    rng = random.Random(seed)
    if not by_protein:
        return _random_split(pairs, val_frac, rng)

    cond = [p for p in pairs if p.protein]
    uncond = [p for p in pairs if not p.protein]
    groups = {}
    for p in cond:
        groups.setdefault(p.protein, []).append(p)
    proteins = sorted(groups)
    rng.shuffle(proteins)
    target = val_frac * len(cond) if val_frac > 0 else 0
    train_c: List[Pair] = []
    val_c: List[Pair] = []
    for i, prot in enumerate(proteins):
        if len(val_c) < target and i < len(proteins) - 1:
            val_c.extend(groups[prot])
        else:
            train_c.extend(groups[prot])
    train_u, val_u = _random_split(uncond, val_frac, rng)
    train, val = train_c + train_u, val_c + val_u
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def filter_in_vocab(pairs: Sequence[Pair], smiles_vocab: Vocab) -> Tuple[List[Pair], int]:
    """Keep only pairs whose SMILES tokens are all in `smiles_vocab` (SMILES must already
    be cleaned/tokenizable). Returns (kept, number_dropped). Needed when a fixed vocabulary
    is shared between pre-training and fine-tuning."""
    kept = [p for p in pairs if smiles_vocab.covers(tokenize_smiles(p.smiles))]
    return kept, len(pairs) - len(kept)


def mix_pairs(
    pairs: Sequence[Pair], max_unconditional_frac: Optional[float], seed: int = 0
) -> List[Pair]:
    """Cap the share of unconditional (empty-protein) pairs at `max_unconditional_frac`
    of the result by randomly subsampling them, so a huge SMILES-only set cannot drown out
    the protein-conditioned pairs. No change if the fraction is None, or if there are no
    conditional pairs (pure pre-training) or no unconditional ones."""
    pairs = list(pairs)
    if max_unconditional_frac is None:
        return pairs
    if not 0.0 <= max_unconditional_frac < 1.0:
        raise ValueError("max_unconditional_frac must be in [0, 1)")
    cond = [p for p in pairs if p.protein]
    uncond = [p for p in pairs if not p.protein]
    if not cond or not uncond:
        return pairs
    max_uncond = int(max_unconditional_frac / (1.0 - max_unconditional_frac) * len(cond))
    if len(uncond) > max_uncond:
        uncond = random.Random(seed).sample(uncond, max_uncond)
    return cond + uncond


# ------------------------------------------------------------------------- datasets
def build_smiles_vocab(pairs: Sequence[Pair]) -> Vocab:
    return Vocab.from_tokens(tokenize_smiles(p.smiles) for p in pairs)


class PairDataset(Dataset):
    """Pre-encoded (protein ids, SMILES ids) examples.

    protein_dropout: probability that an example is served with an EMPTY protein instead
    of its real one (re-drawn on every access, so each epoch differs). This keeps the
    unconditional pathway trained during fine-tuning and acts as conditioning dropout.
    Use only on the training set."""

    def __init__(
        self,
        pairs: Sequence[Pair],
        protein_vocab: Vocab,
        smiles_vocab: Vocab,
        max_src_len: int,
        max_tgt_len: int,
        protein_dropout: float = 0.0,
        seed: int = 0,
    ):
        if not 0.0 <= protein_dropout <= 1.0:
            raise ValueError("protein_dropout must be in [0, 1]")
        self.protein_dropout = protein_dropout
        self._rng = random.Random(seed)
        self._null_src = protein_vocab.encode([], max_len=max_src_len)
        self.items: List[Tuple[List[int], List[int]]] = []
        for p in pairs:
            src = protein_vocab.encode(tokenize_protein(p.protein), max_len=max_src_len)
            tgt_tokens = tokenize_smiles(p.smiles)
            if len(tgt_tokens) + 2 > max_tgt_len:
                raise ValueError(
                    f"SMILES with {len(tgt_tokens)} tokens exceeds max_tgt_len={max_tgt_len}; "
                    "run clean_pairs() with a matching max_smiles_tokens first"
                )
            tgt = smiles_vocab.encode(tgt_tokens)
            self.items.append((src, tgt))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        src, tgt = self.items[idx]
        if self.protein_dropout > 0.0 and self._rng.random() < self.protein_dropout:
            return self._null_src, tgt
        return src, tgt


def _pad(seqs: Sequence[Sequence[int]]) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(batch: Sequence[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
    src, tgt = zip(*batch)
    return _pad(src), _pad(tgt)
