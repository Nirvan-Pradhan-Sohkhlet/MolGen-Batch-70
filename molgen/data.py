"""Data loading, cleaning and PyTorch datasets.

Real training data is (protein sequence, ligand SMILES) pairs, e.g. exported from
BindingDB / ChEMBL / PDBbind. SMILES-only collections (ZINC20, QM9) can be used for
unconditional pre-training by pairing each molecule with an empty ("null") protein.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from .chem import clean_smiles, randomize_smiles
from .protein_encoder import ProteinCache, ensure_cache, pad_embeddings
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
    """Pre-encoded (protein, SMILES ids) examples.

    The protein side is a list of amino-acid token ids (from-scratch encoder), or, when
    `protein_cache` is given (ESM-2 encoder), the cached (L, hidden) embedding matrix of the
    protein; an empty protein is then an (0, hidden) matrix.

    protein_dropout: probability that an example is served with an EMPTY protein instead
    of its real one (re-drawn on every access, so each epoch differs). This keeps the
    unconditional pathway trained during fine-tuning and acts as conditioning dropout.
    Use only on the training set.

    augment_smiles: probability that the target SMILES is served as a RANDOM (non-canonical)
    writing of the same molecule instead of the canonical one (re-drawn on every access). A
    standard way to make SMILES models more robust and more valid: the model sees many spellings
    of each molecule and cannot lean on one fixed atom order. A random writing that is longer than
    max_tgt_len or uses a token outside the vocabulary is replaced by the canonical SMILES.
    Use only on the training set; evaluation and novelty checks always use canonical SMILES."""

    def __init__(
        self,
        pairs: Sequence[Pair],
        protein_vocab: Vocab,
        smiles_vocab: Vocab,
        max_src_len: int,
        max_tgt_len: int,
        protein_dropout: float = 0.0,
        seed: int = 0,
        protein_cache: Optional[ProteinCache] = None,
        augment_smiles: float = 0.0,
    ):
        if not 0.0 <= protein_dropout <= 1.0:
            raise ValueError("protein_dropout must be in [0, 1]")
        if not 0.0 <= augment_smiles <= 1.0:
            raise ValueError("augment_smiles must be in [0, 1]")
        self.protein_dropout = protein_dropout
        self.augment_smiles = augment_smiles
        self._smiles_vocab, self._max_tgt_len = smiles_vocab, max_tgt_len
        self.raw_smiles: List[str] = []
        self._rng = random.Random(seed)
        self.protein_cache = protein_cache
        if protein_cache is None:
            self._null_src = protein_vocab.encode([], max_len=max_src_len)
        else:
            self._null_src = protein_cache.fetch("")
        self.items: list = []
        for p in pairs:
            if protein_cache is None:
                src = protein_vocab.encode(tokenize_protein(p.protein), max_len=max_src_len)
            else:
                src = protein_cache.fetch(p.protein)  # KeyError if the protein was never embedded
            tgt_tokens = tokenize_smiles(p.smiles)
            if len(tgt_tokens) + 2 > max_tgt_len:
                raise ValueError(
                    f"SMILES with {len(tgt_tokens)} tokens exceeds max_tgt_len={max_tgt_len}; "
                    "run clean_pairs() with a matching max_smiles_tokens first"
                )
            tgt = smiles_vocab.encode(tgt_tokens)
            self.items.append((src, tgt))
            self.raw_smiles.append(p.smiles)

    def __len__(self) -> int:
        return len(self.items)

    def _random_target(self, idx: int, rng) -> Optional[List[int]]:
        aug = randomize_smiles(self.raw_smiles[idx], rng)
        if aug is None:
            return None
        try:
            tokens = tokenize_smiles(aug)
        except ValueError:
            return None
        if len(tokens) + 2 > self._max_tgt_len or not self._smiles_vocab.covers(tokens):
            return None
        return self._smiles_vocab.encode(tokens)

    def __getitem__(self, idx: int):
        src, tgt = self.items[idx]
        if self.protein_dropout > 0.0 or self.augment_smiles > 0.0:
            # DataLoader workers each get their own seeded global `random` state; the dataset's own
            # generator would repeat the same draws in every worker.
            rng = random if torch.utils.data.get_worker_info() is not None else self._rng
            if self.augment_smiles > 0.0 and rng.random() < self.augment_smiles:
                tgt = self._random_target(idx, rng) or tgt
            if self.protein_dropout > 0.0 and rng.random() < self.protein_dropout:
                return self._null_src, tgt
        return src, tgt


def _pad(seqs: Sequence[Sequence[int]]) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(batch):
    """Pad a batch. `src` becomes a LongTensor (token ids) or, for cached ESM-2 embeddings, a
    ProteinBatch; `tgt` is always a LongTensor."""
    src, tgt = zip(*batch)
    if isinstance(src[0], torch.Tensor):
        return pad_embeddings(src), _pad(tgt)
    return _pad(src), _pad(tgt)


def source_batch(model_cfg, protein_vocab: Vocab, sequences: Sequence[str], device=None,
                 esm_model: Optional[str] = None, esm_cache_path: Optional[str] = None):
    """The model's `src` input for a list of protein strings (an empty string = no protein).

    From-scratch encoder: a padded LongTensor of amino-acid ids. ESM-2 encoder: a ProteinBatch
    built from the process-wide embedding cache (ESM-2 is loaded and run only for proteins not
    yet cached). `esm_model` overrides the model name stored in the checkpoint, for example a
    local directory on a cluster without internet access."""
    if model_cfg.encoder_type == "scratch":
        ids = [protein_vocab.encode(tokenize_protein(s), max_len=model_cfg.max_src_len) for s in sequences]
        out = _pad(ids)
    else:
        name = esm_model or model_cfg.esm_name
        cache = ensure_cache(name, sequences, cache_path=esm_cache_path, device=str(device) if device else None,
                             verbose=False)
        if cache.hidden != model_cfg.esm_dim:
            raise ValueError(f"ESM-2 model {name!r} has hidden size {cache.hidden}, but this checkpoint "
                             f"was trained with hidden size {model_cfg.esm_dim}")
        out = pad_embeddings([cache.fetch(s) for s in sequences])
    return out.to(device) if device is not None else out
