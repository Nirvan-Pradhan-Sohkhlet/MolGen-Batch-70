"""ESM-2 protein encoder support: tokenisation, embedding, caching and batching.

Design
------
ESM-2 (Lin et al., Science 2023) is a protein language model pre-trained on ~65M sequences. molgen
uses it as a FROZEN feature extractor: every protein is embedded once into a (residues x hidden)
matrix, the matrices are cached, and training only updates the small SMILES decoder plus a
projection/adapter on top. Reasons: (1) the datasets have a few hundred to a few thousand distinct
proteins, so embedding each one once is far cheaper than running ESM-2 on every example; (2) a few
thousand protein-ligand pairs cannot fine-tune a 150M-650M parameter model without overfitting.

The embeddings are the last hidden state of ``transformers.EsmModel`` (after its final layer norm),
one row per residue, with the <cls> and <eos> rows removed. Sequences longer than 1022 residues
(ESM-2's context limit) are truncated.

Offline clusters: compute nodes often have no internet. Download the model once on a login node
(``python experiments/download_esm.py``) and pass the local directory as ``--esm-model``.

The tokenisation below follows the ESM-2 alphabet (33 tokens). ``experiments/check_esm.py``
compares it with the official Hugging Face tokenizer when the real weights are available.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import torch

DEFAULT_ESM = "facebook/esm2_t30_150M_UR50D"
ESM_MAX_RESIDUES = 1022  # ESM-2 context is 1024 positions including <cls> and <eos>

# ESM-2 vocabulary (ids 0..32), as in the official checkpoints (vocab_size 33).
ESM_ALPHABET = (
    "<cls>", "<pad>", "<eos>", "<unk>",
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
    "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>",
)
ESM_TOK = {t: i for i, t in enumerate(ESM_ALPHABET)}
ESM_CLS, ESM_PAD, ESM_EOS, ESM_UNK = ESM_TOK["<cls>"], ESM_TOK["<pad>"], ESM_TOK["<eos>"], ESM_TOK["<unk>"]

# hidden sizes of the public ESM-2 checkpoints (anything else is read from its config.json)
KNOWN_ESM_DIMS = {
    "facebook/esm2_t6_8M_UR50D": 320,
    "facebook/esm2_t12_35M_UR50D": 480,
    "facebook/esm2_t30_150M_UR50D": 640,
    "facebook/esm2_t33_650M_UR50D": 1280,
    "facebook/esm2_t36_3B_UR50D": 2560,
    "facebook/esm2_t48_15B_UR50D": 5120,
}


def clean_protein(seq: str) -> str:
    return seq.strip().upper()


def esm_token_ids(seq: str, max_residues: int = ESM_MAX_RESIDUES) -> List[int]:
    """<cls> + residues (truncated to max_residues; unknown letters -> <unk>) + <eos>."""
    residues = clean_protein(seq)[:max_residues]
    return [ESM_CLS] + [ESM_TOK.get(c, ESM_UNK) for c in residues] + [ESM_EOS]


def esm_hidden_size(name_or_path: str) -> int:
    """Hidden size of an ESM-2 checkpoint without loading its weights."""
    if name_or_path in KNOWN_ESM_DIMS:
        return KNOWN_ESM_DIMS[name_or_path]
    from transformers import AutoConfig

    return int(AutoConfig.from_pretrained(name_or_path).hidden_size)


# ----------------------------------------------------------------------------- batching
@dataclass
class ProteinBatch:
    """A padded batch of protein embeddings, the `src` input of an ESM-based model.

    emb       (B, L, H) residue embeddings, zero padded
    pad_mask  (B, L) True where padded (position 0 of an empty protein is NOT padding)
    is_null   (B,)  True for an empty protein; the model substitutes its learned null vector
    """

    emb: torch.Tensor
    pad_mask: torch.Tensor
    is_null: torch.Tensor

    def to(self, device) -> "ProteinBatch":
        return ProteinBatch(self.emb.to(device), self.pad_mask.to(device), self.is_null.to(device))

    def pin_memory(self) -> "ProteinBatch":
        return ProteinBatch(self.emb.pin_memory(), self.pad_mask.pin_memory(), self.is_null.pin_memory())

    def size(self, dim: int = 0) -> int:
        return self.emb.size(dim)

    def __len__(self) -> int:
        return self.emb.size(0)

    @property
    def device(self) -> torch.device:
        return self.emb.device


def pad_embeddings(embs: Sequence[torch.Tensor]) -> ProteinBatch:
    """Stack per-protein (L_i, H) matrices; an (0, H) matrix is an empty (null) protein."""
    hidden = embs[0].size(-1)
    lengths = torch.tensor([e.size(0) for e in embs])
    width = max(1, int(lengths.max()))
    out = torch.zeros(len(embs), width, hidden, dtype=embs[0].dtype)
    for i, e in enumerate(embs):
        if e.size(0):
            out[i, : e.size(0)] = e
    effective = lengths.clamp(min=1)
    pad_mask = torch.arange(width).unsqueeze(0) >= effective.unsqueeze(1)
    return ProteinBatch(out, pad_mask, lengths.eq(0))


# ----------------------------------------------------------------------------- embedder
class EsmEmbedder:
    """Frozen ESM-2 that turns protein sequences into per-residue embeddings."""

    def __init__(self, name_or_path: str = DEFAULT_ESM, device: Optional[str] = None,
                 max_residues: int = ESM_MAX_RESIDUES, autocast: bool = True):
        try:
            from transformers import EsmModel
        except ImportError as e:  # pragma: no cover
            raise ImportError("ESM-2 needs the 'transformers' package: pip install transformers") from e
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = EsmModel.from_pretrained(name_or_path, add_pooling_layer=False).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.name = name_or_path
        self.hidden = int(self.model.config.hidden_size)
        self.max_residues = min(max_residues, ESM_MAX_RESIDUES)
        self.autocast = autocast and self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def embed(self, sequences: Iterable[str], batch_size: int = 8) -> Dict[str, torch.Tensor]:
        """{cleaned sequence -> (n_residues, hidden) float16 CPU tensor}. Empty sequences are skipped."""
        seqs = sorted({clean_protein(s) for s in sequences if clean_protein(s)}, key=len)
        out: Dict[str, torch.Tensor] = {}
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i : i + batch_size]
            ids = [esm_token_ids(s, self.max_residues) for s in batch]
            width = max(len(x) for x in ids)
            input_ids = torch.full((len(batch), width), ESM_PAD, dtype=torch.long)
            attn = torch.zeros(len(batch), width, dtype=torch.long)
            for j, x in enumerate(ids):
                input_ids[j, : len(x)] = torch.tensor(x)
                attn[j, : len(x)] = 1
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                h = self.model(input_ids=input_ids.to(self.device),
                               attention_mask=attn.to(self.device)).last_hidden_state
            h = h.float().cpu()
            for j, s in enumerate(batch):
                rows = h[j, 1 : len(ids[j]) - 1]  # drop <cls> and <eos>
                half = rows.to(torch.float16)
                out[s] = half if torch.isfinite(half).all() else rows  # keep float32 if fp16 overflows
        return out


# --------------------------------------------------------------------------------- cache
class ProteinCache:
    """sequence -> cached ESM-2 embedding. Saved to / loaded from a single .pt file."""

    def __init__(self, esm_name: str, hidden: Optional[int], max_residues: int = ESM_MAX_RESIDUES,
                 emb: Optional[Dict[str, torch.Tensor]] = None):
        self.esm_name, self.hidden, self.max_residues = esm_name, hidden, max_residues
        self.emb: Dict[str, torch.Tensor] = dict(emb or {})

    def __len__(self) -> int:
        return len(self.emb)

    def missing(self, sequences: Iterable[str]) -> List[str]:
        return sorted({clean_protein(s) for s in sequences if clean_protein(s)} - set(self.emb))

    def fetch(self, seq: str) -> torch.Tensor:
        """The (L, H) embedding of `seq`, or an (0, H) tensor for an empty protein."""
        key = clean_protein(seq)
        if not key:
            return torch.empty(0, self.hidden, dtype=torch.float16)
        if key not in self.emb:
            raise KeyError(f"protein of length {len(key)} is not in the embedding cache; "
                           "build it first (python -m molgen.protein_encoder)")
        return self.emb[key]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        torch.save({"esm_name": self.esm_name, "hidden": self.hidden,
                    "max_residues": self.max_residues, "emb": self.emb}, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "ProteinCache":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(d["esm_name"], int(d["hidden"]), int(d["max_residues"]), d["emb"])


_CACHES: Dict[str, ProteinCache] = {}
_EMBEDDERS: Dict[tuple, EsmEmbedder] = {}


def get_embedder(esm_model: str, device: Optional[str] = None, max_residues: int = ESM_MAX_RESIDUES) -> EsmEmbedder:
    """One loaded ESM-2 per (model, device) per process."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (esm_model, dev)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = EsmEmbedder(esm_model, dev, max_residues)
    return _EMBEDDERS[key]


def ensure_cache(
    esm_model: str,
    sequences: Iterable[str] = (),
    cache_path: Optional[str] = None,
    device: Optional[str] = None,
    max_residues: int = ESM_MAX_RESIDUES,
    batch_size: int = 8,
    save: bool = True,
    verbose: bool = True,
) -> ProteinCache:
    """Return the process-wide cache for `esm_model`, embedding (and saving) any missing sequences.

    If `cache_path` exists it is loaded first, so a cache built once on a GPU node is reused by
    later jobs. ESM-2 itself is only loaded when something is missing."""
    cache = _CACHES.get(esm_model)
    if cache is None:
        if cache_path and os.path.exists(cache_path):
            cache = ProteinCache.load(cache_path)
            if verbose:
                print(f"loaded protein embedding cache {cache_path}: {len(cache)} proteins, hidden {cache.hidden}")
        else:
            cache = ProteinCache(esm_model, None, max_residues)
        _CACHES[esm_model] = cache
    missing = cache.missing(sequences)
    if missing:
        emb = get_embedder(esm_model, device, max_residues)
        if cache.hidden is not None and cache.hidden != emb.hidden:
            raise ValueError(f"cache hidden size {cache.hidden} != ESM-2 hidden size {emb.hidden}; "
                             "the cache was built with a different ESM-2 model")
        cache.hidden = emb.hidden
        if verbose:
            print(f"embedding {len(missing)} proteins with {esm_model} on {emb.device} ...")
        cache.emb.update(emb.embed(missing, batch_size))
        if cache_path and save:
            cache.save(cache_path)
            if verbose:
                print(f"saved protein embedding cache to {cache_path} ({len(cache)} proteins)")
    if cache.hidden is None:
        cache.hidden = esm_hidden_size(esm_model)
    return cache


def main(argv=None) -> None:
    """Pre-compute the embedding cache for every protein in a CSV (do this once, on a GPU node)."""
    import argparse

    import pandas as pd

    p = argparse.ArgumentParser(description="Embed all proteins of a CSV with ESM-2 and save a cache")
    p.add_argument("--csv", required=True, action="append", help="CSV with a protein column (repeatable)")
    p.add_argument("--protein-col", default="sequence")
    p.add_argument("--esm-model", default=DEFAULT_ESM, help="Hugging Face id or a local directory")
    p.add_argument("--out", required=True, help="cache file to write, e.g. data/esm2_150M_cache.pt")
    p.add_argument("--max-residues", type=int, default=ESM_MAX_RESIDUES)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    seqs: set = set()
    for path in args.csv:
        col = pd.read_csv(path, usecols=[args.protein_col], dtype=str)[args.protein_col].dropna()
        seqs |= {clean_protein(s) for s in col if clean_protein(s)}
    cache = ensure_cache(args.esm_model, sorted(seqs), args.out, args.device, args.max_residues, args.batch_size)
    lens = [len(s) for s in seqs]
    print(f"{len(cache)} proteins cached, hidden {cache.hidden}; "
          f"{sum(l > cache.max_residues for l in lens)} truncated to {cache.max_residues} residues")


if __name__ == "__main__":
    main()
