"""Tokenizers and vocabularies for protein sequences (source) and SMILES (target)."""
from __future__ import annotations

import json
import re
from typing import Iterable, List, Optional, Sequence

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

# Order matters in the alternation: two-letter atoms (Br, Cl) must come before B and C.
_SMILES_RE = re.compile(
    r"(\[[^\]]+]|Br|Cl|N|O|S|P|F|I|B|C|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

# 20 standard amino acids + X (unknown), B, Z (ambiguous), U, O (rare)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYXBZUO"


def tokenize_smiles(smiles: str) -> List[str]:
    """Split a SMILES string into atom/bond tokens. Raises ValueError if it cannot be
    tokenized losslessly (so that we never silently train on corrupted strings)."""
    tokens = _SMILES_RE.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"SMILES could not be tokenized losslessly: {smiles!r}")
    return tokens


def tokenize_protein(sequence: str) -> List[str]:
    """Character-level tokenization. Anything outside AMINO_ACIDS becomes 'X'."""
    return [c if c in AMINO_ACIDS else "X" for c in sequence.strip().upper()]


class Vocab:
    """Token <-> id mapping. Ids 0-3 are always the special tokens."""

    def __init__(self, itos: Sequence[str]):
        itos = list(itos)
        if itos[: len(SPECIALS)] != SPECIALS:
            raise ValueError("Vocabulary must start with the special tokens")
        if len(set(itos)) != len(itos):
            raise ValueError("Vocabulary contains duplicate tokens")
        self.itos: List[str] = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def from_tokens(cls, token_lists: Iterable[Iterable[str]]) -> "Vocab":
        seen = set()
        for toks in token_lists:
            seen.update(toks)
        seen.difference_update(SPECIALS)
        return cls(SPECIALS + sorted(seen))

    @classmethod
    def protein(cls) -> "Vocab":
        return cls(SPECIALS + list(AMINO_ACIDS))

    def save(self, path: str) -> None:
        """Write the vocabulary as JSON so every training stage can share identical ids."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"itos": self.itos}, fh)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh)["itos"])

    def covers(self, tokens: Iterable[str]) -> bool:
        """True if every token is in the vocabulary (specials excluded from the check)."""
        return all(t in self.stoi for t in tokens)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str], max_len: Optional[int] = None) -> List[int]:
        """[BOS] + ids + [EOS]. If max_len is given, the body is truncated so the total
        length (including BOS/EOS) never exceeds max_len."""
        ids = [self.stoi.get(t, UNK_ID) for t in tokens]
        if max_len is not None:
            if max_len < 2:
                raise ValueError("max_len must be at least 2")
            ids = ids[: max_len - 2]
        return [BOS_ID] + ids + [EOS_ID]

    def decode(self, ids: Iterable[int]) -> List[str]:
        """Convert ids back to tokens, stopping at the first EOS and skipping specials."""
        out: List[str] = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if i < len(SPECIALS):
                continue
            out.append(self.itos[i])
        return out
