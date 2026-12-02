"""Baselines and controls for judging whether a protein-conditioned generator is worth anything.

A generative model is only interesting if it beats cheap alternatives, so every experiment reports
these next to the model:

* empty   - the SAME trained model asked for molecules with NO protein. If the molecules it makes
            for the real protein are no closer to the protein's known binders than these, the model
            is not using the protein (a generation-level version of molgen.diagnostics).
* wrong   - molecules generated for a different protein, scored against this protein's binders.
* random  - random training molecules, scored the same way.
* neighbor- "copy the answer of the most similar training protein": take known binders of the
            training protein whose sequence is most similar to the query. Needs no model at all, and
            kinases are so similar to each other that it is a strong baseline. A conditioned model
            that cannot beat it has learned little beyond lookup.
* shuffled- a control TRAINING run in which the protein-ligand assignment is randomly permuted
            (shuffle_protein_assignment). It keeps the data's marginals but destroys any real
            protein-ligand relationship, so what it scores is the floor for a model that cannot
            have learned the relationship. The real model should beat it on held-out proteins.

Sequence similarity here is the cosine similarity of 3-mer count vectors: a cheap, dependency-free
proxy for homology, good enough to rank kinases by relatedness but not an alignment score.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .data import Pair


def kmer_profile(seq: str, k: int = 3) -> Counter:
    seq = seq.strip().upper()
    return Counter(seq[i : i + k] for i in range(max(0, len(seq) - k + 1)))


def kmer_cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(key, 0) for key, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def nearest_protein(query: str, candidates: Sequence[str], k: int = 3) -> Tuple[Optional[str], float]:
    """The candidate sequence most similar to `query` (by 3-mer cosine) and that similarity.
    A candidate identical to the query is skipped, so a protein is never its own neighbour."""
    q = kmer_profile(query, k)
    best, best_sim = None, -1.0
    for cand in candidates:
        if cand == query:
            continue
        sim = kmer_cosine(q, kmer_profile(cand, k))
        if sim > best_sim:
            best, best_sim = cand, sim
    return best, max(best_sim, 0.0)


def ligands_by_protein(pairs: Sequence[Pair]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for p in pairs:
        if p.protein:
            out.setdefault(p.protein, []).append(p.smiles)
    return out


def neighbor_samples(
    query: str, train_by_protein: Dict[str, List[str]], n: int, rng: random.Random
) -> Tuple[List[str], float]:
    """Up to `n` known ligands of the training protein most similar to `query` (a random subset if
    it has more than n), and the similarity of that protein to the query."""
    protein, sim = nearest_protein(query, list(train_by_protein))
    if protein is None:
        return [], 0.0
    pool = sorted(set(train_by_protein[protein]))
    if len(pool) > n:
        pool = rng.sample(pool, n)
    return pool, sim


def shuffle_protein_assignment(pairs: Sequence[Pair], rng: random.Random) -> List[Pair]:
    """Randomly reassign the protein column among the pairs (ligands keep their order). Every
    protein keeps its number of pairs; only which ligands it is paired with changes."""
    proteins = [p.protein for p in pairs]
    rng.shuffle(proteins)
    return [Pair(prot, p.smiles) for prot, p in zip(proteins, pairs)]
