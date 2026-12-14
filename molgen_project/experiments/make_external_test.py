"""Build a leakage-controlled EXTERNAL test set from BindingDB (or any BindingDB-style TSV).

Why: the main test set is held out of the SAME databases the model trained on. This script builds a
second test set from BindingDB that the trained model has not seen in any form it can exploit:

  1. only affinity measurements (default Ki and Kd, binder if <= 1 uM, i.e. p >= 6), human targets,
     single-chain targets, and NOT rows whose "Curation/DataSource" mentions ChEMBL (BindingDB
     re-imports ChEMBL, which was a training source, so those rows would leak);
  2. proteins identical to a training protein are removed, and so is every protein whose 3-mer
     cosine similarity to ANY training protein is >= --similarity-threshold (default 0.5, the same
     proxy used to cluster the training proteins; it is not a sequence-identity measure);
  3. binders that appear in the training pairs or the pre-training set are removed, so "recovery"
     and the Tanimoto scores are measured against molecules the model could not have memorised;
  4. proteins left with fewer than --min-binders binders are dropped (run_experiment.py needs 20);
  5. (default) near-duplicate test proteins (mutants, orthologs) are collapsed to one representative,
     the one with the most binders, so the test statistics are not dominated by one protein family.

Usage (on the lab PC, from molgen_project/):

    python experiments/make_external_test.py --bindingdb data/BindingDB_All.tsv \\
        --train-csv data/merged_final/pairs_train.csv \\
        --exclude-ligands data/merged_final/pairs_train.csv data/merged_final/smiles_pretrain.smi \\
        --out-dir data/bindingdb_external

Writes pairs_test_bindingdb.csv (sequence, smiles, protein_name) and external_report.json (counts at
every stage). Then evaluate a trained run on it with run_experiment.py --skip-train (see hpc/README.md).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molgen.merge import _clean_protein, _clean_smiles_column  # noqa: E402

PROTEIN_COLS = ["BindingDB Target Chain Sequence", "BindingDB Target Chain Sequence 1"]
SMILES_COLS = ["Ligand SMILES", "SMILES"]
NAME_COLS = ["Target Name", "Target Name Assigned by Curator or DataSource"]
ORGANISM_COLS = ["Target Source Organism According to Curator or DataSource", "Organism"]
SOURCE_COLS = ["Curation/DataSource"]
CHAIN_COUNT_HINT = "Number of Protein Chains"


def _first_present(candidates: Sequence[str], header: List[str]) -> Optional[str]:
    return next((c for c in candidates if c in header), None)


def _require(candidates: Sequence[str], header: List[str], what: str) -> str:
    col = _first_present(candidates, header)
    if col is None:
        shown = ", ".join(repr(c) for c in header[:40]) + (" ..." if len(header) > 40 else "")
        raise SystemExit(f"none of {list(candidates)} ({what}) is a column of the file. Columns: {shown}")
    return col


# ----------------------------------------------------------------------------- BindingDB
def load_bindingdb(path: str, measures: Sequence[str] = ("Ki", "Kd"), min_p: float = 6.0,
                   organism: str = "Homo sapiens", exclude_source: str = "ChEMBL",
                   single_chain: bool = True, chunksize: int = 200_000) -> (pd.DataFrame, Dict):
    """Read the TSV in chunks and return [sequence, smiles, protein_name] rows that pass the filters."""
    csv_kw = dict(sep="\t", quoting=3, on_bad_lines="skip")  # quoting=3: quotes are ordinary text
    header = list(pd.read_csv(path, nrows=0, **csv_kw).columns)
    prot = _require(PROTEIN_COLS, header, "protein sequence")
    smi = _require(SMILES_COLS, header, "ligand SMILES")
    name = _first_present(NAME_COLS, header)
    org = _require(ORGANISM_COLS, header, "organism") if organism else None
    # a missing source column must be an error: silently skipping it would let ChEMBL rows through
    src = _require(SOURCE_COLS, header, "data source, needed to drop ChEMBL-derived rows") if exclude_source else None
    chains = next((c for c in header if CHAIN_COUNT_HINT in c), None) if single_chain else None
    mcols = [_require([f"{m} (nM)"], header, f"{m} measurement") for m in measures]
    usecols = list(dict.fromkeys([c for c in [prot, smi, name, org, src, chains, *mcols] if c]))

    parts, n_read = [], 0
    for chunk in pd.read_csv(path, usecols=usecols, dtype=str, chunksize=chunksize, low_memory=False, **csv_kw):
        n_read += len(chunk)
        keep = pd.Series(True, index=chunk.index)
        if org:
            keep &= chunk[org].fillna("").str.lower().str.contains(organism.lower(), regex=False)
        if src:
            keep &= ~chunk[src].fillna("").str.lower().str.contains(exclude_source.lower(), regex=False)
        if chains:
            keep &= pd.to_numeric(chunk[chains], errors="coerce") == 1
        # p = -log10(nM / 1e9); censored values such as ">10000" become NaN and never count as binders
        pvals = pd.concat(
            [-np.log10(pd.to_numeric(chunk[c], errors="coerce").where(lambda s: s > 0) / 1e9) for c in mcols], axis=1)
        keep &= pvals.max(axis=1) >= min_p
        sub = chunk[keep]
        parts.append(pd.DataFrame({
            "sequence": sub[prot], "smiles": sub[smi],
            "protein_name": sub[name].fillna("") if name else "",
        }))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["sequence", "smiles", "protein_name"])
    stats = {"rows_read": int(n_read), "rows_after_filters": int(len(df))}
    df["sequence"] = df["sequence"].map(_clean_protein)
    df = df.dropna(subset=["sequence"])
    df["smiles"] = _clean_smiles_column(df["smiles"])
    df = df.dropna(subset=["smiles"]).drop_duplicates(["sequence", "smiles"]).reset_index(drop=True)
    stats["valid_unique_pairs"] = int(len(df))
    stats["valid_proteins"] = int(df["sequence"].nunique())
    return df, stats


# ----------------------------------------------------------------------------- similarity
def _kmer_matrix(seqs: Sequence[str], vocab: Dict[str, int], k: int = 3) -> np.ndarray:
    """L2-normalised k-mer count matrix; the dot product of two rows is exactly the 3-mer cosine
    used by molgen.baselines.kmer_cosine and make_protein_clusters.py."""
    m = np.zeros((len(seqs), len(vocab)), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j in range(len(s) - k + 1):
            idx = vocab.get(s[j:j + k])
            if idx is not None:
                m[i, idx] += 1.0
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


def _vocab(*groups: Iterable[str], k: int = 3) -> Dict[str, int]:
    kmers: Set[str] = set()
    for g in groups:
        for s in g:
            kmers.update(s[j:j + k] for j in range(len(s) - k + 1))
    return {km: i for i, km in enumerate(sorted(kmers))}


def max_similarity_to_reference(queries: Sequence[str], reference: Sequence[str], chunk: int = 512) -> np.ndarray:
    """For every query, its highest 3-mer cosine similarity to any reference sequence (1.0 if identical)."""
    queries, reference = list(queries), list(reference)
    if not queries or not reference:
        return np.zeros(len(queries))
    vocab = _vocab(queries, reference)
    ref = _kmer_matrix(reference, vocab)
    ref_set = set(reference)
    out = np.zeros(len(queries))
    for a in range(0, len(queries), chunk):
        q = _kmer_matrix(queries[a:a + chunk], vocab)
        out[a:a + chunk] = (q @ ref.T).max(axis=1)
    for i, s in enumerate(queries):
        if s in ref_set:
            out[i] = 1.0  # also covers sequences shorter than k, whose k-mer profile is empty
    return out


def collapse_similar(seqs_by_priority: Sequence[str], threshold: float) -> List[str]:
    """Greedy non-redundant subset: walk the sequences in the given order and keep one only if its
    3-mer cosine to every already-kept sequence is below `threshold`."""
    seqs = list(seqs_by_priority)
    if not seqs:
        return []
    vocab = _vocab(seqs)
    mat = _kmer_matrix(seqs, vocab)
    kept_idx: List[int] = []
    kept_mat = np.empty_like(mat)
    for i in range(len(seqs)):
        if kept_idx and float((kept_mat[:len(kept_idx)] @ mat[i]).max()) >= threshold:
            continue
        kept_mat[len(kept_idx)] = mat[i]
        kept_idx.append(i)
    return [seqs[i] for i in kept_idx]


# ----------------------------------------------------------------------------- ligands
def load_smiles_set(paths: Iterable[str]) -> Set[str]:
    """SMILES from the given files: a CSV with a `smiles` column, or a .smi/.txt file with one
    SMILES (first whitespace/comma separated token) per line. Files written by molgen.merge are
    already canonical, which is what is compared against."""
    out: Set[str] = set()
    for p in paths:
        if p.lower().endswith(".csv"):
            out.update(pd.read_csv(p, usecols=["smiles"], dtype=str)["smiles"].dropna())
        else:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    tok = line.replace(",", " ").split()
                    if tok:
                        out.add(tok[0])
    return out


# ----------------------------------------------------------------------------- pipeline
def build_external_test(df: pd.DataFrame, train_sequences: Iterable[str], exclude_smiles: Set[str],
                        similarity_threshold: float = 0.5, min_binders: int = 20,
                        collapse: bool = True, remove_train_proteins: bool = True) -> (pd.DataFrame, Dict):
    """Apply the leakage controls to BindingDB pairs. Returns (test pairs, report).

    remove_train_proteins=False keeps proteins that are also in the training data (tier B, "seen
    proteins, unseen ligands"): the ligand exclusion still applies, so the test then asks whether the
    model proposes new chemotypes for known targets, not whether it generalises to new proteins."""
    report: Dict = {"input_pairs": int(len(df)), "input_proteins": int(df["sequence"].nunique())}
    train_seqs = sorted(set(train_sequences))
    prots = sorted(df["sequence"].unique())

    sim = dict(zip(prots, max_similarity_to_reference(prots, train_seqs)))
    train_set = set(train_seqs)
    identical = {p for p in prots if p in train_set}
    too_similar = {p for p in prots if sim[p] >= similarity_threshold} - identical
    if remove_train_proteins:
        df = df[~df["sequence"].isin(identical | too_similar)]
    report.update(proteins_identical_to_train=len(identical),
                  proteins_similar_to_train=len(too_similar),
                  train_proteins_removed=bool(remove_train_proteins),
                  similarity_threshold=similarity_threshold,
                  proteins_after_protein_filter=int(df["sequence"].nunique()))

    n0 = len(df)
    df = df[~df["smiles"].isin(exclude_smiles)]
    report.update(pairs_removed_ligand_in_training=int(n0 - len(df)))

    counts = df.groupby("sequence")["smiles"].nunique()
    keep = set(counts[counts >= min_binders].index)
    df = df[df["sequence"].isin(keep)]
    report.update(min_binders=min_binders, proteins_with_enough_binders=len(keep))

    if collapse and len(keep):
        order = sorted(keep, key=lambda q: (-int(counts[q]), q))  # most binders first; ties by sequence (deterministic)
        representatives = set(collapse_similar(order, similarity_threshold))
        report["proteins_removed_as_near_duplicates"] = len(keep) - len(representatives)
        df = df[df["sequence"].isin(representatives)]

    # one name per sequence, unique across the file (run_experiment.py keys its results by name)
    first_name = df.groupby("sequence")["protein_name"].first()
    used: Dict[str, int] = {}
    names: Dict[str, str] = {}
    for seq in first_name.index:
        base = first_name[seq] or "BindingDB_protein"
        used[base] = used.get(base, 0) + 1
        names[seq] = base if used[base] == 1 else f"{base}_{used[base]}"
    df = df.assign(protein_name=df["sequence"].map(names)).reset_index(drop=True)

    final_counts = df.groupby("sequence")["smiles"].nunique()
    final_sim = [sim[s] for s in final_counts.index]
    report.update(
        final_pairs=int(len(df)), final_proteins=int(df["sequence"].nunique()),
        binders_per_protein_median=float(final_counts.median()) if len(final_counts) else 0.0,
        binders_per_protein_min=int(final_counts.min()) if len(final_counts) else 0,
        max_similarity_to_train_mean=round(float(np.mean(final_sim)), 4) if final_sim else None,
        max_similarity_to_train_max=round(float(np.max(final_sim)), 4) if final_sim else None,
    )
    return df, report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bindingdb", required=True, help="BindingDB_All.tsv (tab separated)")
    ap.add_argument("--train-csv", required=True, help="pairs_train.csv the model was trained on")
    ap.add_argument("--exclude-ligands", nargs="+", default=[],
                    help="files whose SMILES must not appear among the test binders "
                         "(pairs_train.csv, smiles_pretrain.smi)")
    ap.add_argument("--out-dir", default="data/bindingdb_external")
    ap.add_argument("--measures", nargs="+", default=["Ki", "Kd"], help="BindingDB columns '<name> (nM)'")
    ap.add_argument("--min-p", type=float, default=6.0, help="binder if p = -log10(M) >= this (6 = 1 uM)")
    ap.add_argument("--organism", default="Homo sapiens", help="substring; '' keeps all organisms")
    ap.add_argument("--exclude-source", default="ChEMBL",
                    help="drop rows whose Curation/DataSource contains this; '' keeps all rows")
    ap.add_argument("--allow-multichain", action="store_true", help="keep multi-chain targets")
    ap.add_argument("--similarity-threshold", type=float, default=0.5)
    ap.add_argument("--min-binders", type=int, default=20)
    ap.add_argument("--keep-redundant", action="store_true", help="do not collapse near-duplicate test proteins")
    ap.add_argument("--keep-train-proteins", action="store_true",
                    help="tier B: keep proteins that are also in training (their binders are still "
                         "filtered for ligand overlap); tests new chemotypes for known targets, NOT new proteins")
    ap.add_argument("--chunksize", type=int, default=200_000)
    a = ap.parse_args(argv)

    df, load_stats = load_bindingdb(a.bindingdb, a.measures, a.min_p, a.organism, a.exclude_source,
                                    not a.allow_multichain, a.chunksize)
    print(f"BindingDB: {load_stats}")
    train_seqs = pd.read_csv(a.train_csv, usecols=["sequence"], dtype=str)["sequence"].dropna().unique()
    exclude = load_smiles_set(a.exclude_ligands)
    print(f"{len(train_seqs)} training proteins, {len(exclude)} ligands to exclude")
    test_df, report = build_external_test(df, train_seqs, exclude, a.similarity_threshold,
                                          a.min_binders, not a.keep_redundant,
                                          remove_train_proteins=not a.keep_train_proteins)
    report.update(load=load_stats, measures=a.measures, min_p=a.min_p, organism=a.organism,
                  exclude_source=a.exclude_source, single_chain=not a.allow_multichain)
    os.makedirs(a.out_dir, exist_ok=True)
    out_csv = os.path.join(a.out_dir, "pairs_test_bindingdb.csv")
    test_df.to_csv(out_csv, index=False)
    with open(os.path.join(a.out_dir, "external_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print(f"wrote {out_csv}")
    if report["final_proteins"] == 0:
        print("WARNING: no protein survived. Lower --min-binders or raise --similarity-threshold, "
              "and check the filters in the report above.")


if __name__ == "__main__":
    main()