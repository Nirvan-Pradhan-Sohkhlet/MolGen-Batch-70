"""Merge several datasets into leakage-aware files for staged training.

Why this exists
---------------
Sources differ in format and meaning (Kd vs Ki vs KIBA score; protein-ligand pairs vs
SMILES-only lists), and the same protein or ligand often appears in several of them. A
naive concatenation + random split therefore leaks test proteins/ligands into training and
mixes incompatible activity definitions. This tool:

* reads each source through one JSON config entry (explicit columns, binder threshold),
* cleans SMILES (largest fragment, canonical) and proteins, drops invalid rows,
* removes duplicate (protein, ligand) pairs across sources (remembering which sources had it),
* holds out whole protein groups as a test set (identical sequences always stay together;
  optionally also proteins sharing a base gene name),
* by default removes every test ligand from the training pairs and from the pre-training
  set, so held-out evaluation measures generation, not memorisation,
* writes one shared SMILES vocabulary so pre-training and fine-tuning use identical token ids.

Config (JSON)::

    {"sources": [
      {"name": "kinase", "kind": "pairs", "path": "kinase_binders.csv",
       "protein_col": "sequence", "smiles_col": "smiles", "name_col": "protein_name"},
      {"name": "bindingdb", "kind": "pairs", "path": "BindingDB_All.tsv", "sep": "\\t",
       "protein_col": "BindingDB Target Chain Sequence", "smiles_col": "Ligand SMILES",
       "score_col": "Ki (nM)", "transform": "nM_to_p", "min_score": 7.0},
      {"name": "zinc", "kind": "smiles", "path": "zinc_subset.smi", "limit": 1000000}
    ]}

``transform: "nM_to_p"`` converts nM values to p-values (-log10(x / 1e9)), so a larger
number always means stronger binding and ``min_score`` is the binder threshold. Values that
are not plain numbers (for example ">10000") are treated as missing and dropped.

Column names differ between releases of the same database, so ``protein_col``, ``smiles_col``,
``score_col``, ``name_col`` and ``filter_col`` may each be a LIST of candidate names; the first one
present in the file's header is used, and a clear error lists the available columns if none is.
Optional per-source keys: ``filter_col`` with ``filter_contains`` (case-insensitive substring, for
example keep organism "Homo sapiens") or ``filter_equals``; ``on_bad_lines`` ("skip" by default,
because large database dumps contain a few malformed rows); ``no_quotes`` (true = treat quote
characters as ordinary text if the file fails to parse).

Homology-aware split: identical sequences (and, with --group-by-name, shared gene names) are kept
together, but mutants, orthologs and paralogs with different names are NOT detected, so a held-out
protein can have a near-identical training twin and inflate the results. With BindingDB or ChEMBL
this is a real problem. Cluster the proteins first (experiments/make_protein_clusters.py, MMseqs2
at 30-40% identity) and pass --cluster-file: every cluster then goes entirely to train or to test.

--max-per-protein N caps the training pairs per protein (random, seeded). A few proteins have
thousands of ligands in BindingDB/ChEMBL and would otherwise dominate training. The cap is applied
to training pairs only, after the leakage control; held-out proteins keep all their binders.

Usage::

    python -m molgen.merge --config merge_config.json --out-dir data/merged \\
        --test-frac 0.1 --group-by-name --cluster-file data/protein_clusters.csv --max-per-protein 500
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .chem import clean_smiles
from .data import read_smiles_only
from .tokenizer import Vocab, tokenize_smiles

PAIR_COLUMNS = ["sequence", "smiles", "protein_name", "sources"]


def base_protein_name(name) -> str:
    """Heuristic gene-level name: 'ABL1(E255K)-phosphorylated' -> 'ABL1'."""
    return re.split(r"[\(\-]", str(name))[0].strip().upper()


def _clean_protein(seq) -> Optional[str]:
    if not isinstance(seq, str):
        return None
    seq = seq.strip().upper()
    return seq if seq and seq.isalpha() else None


def _clean_smiles_column(series: pd.Series) -> pd.Series:
    """Clean each distinct SMILES once (datasets repeat ligands heavily)."""
    mapping = {s: clean_smiles(s) if isinstance(s, str) else None for s in series.unique()}
    return series.map(mapping)


# --------------------------------------------------------------------------- loading
def _resolve_col(candidates, header: List[str], source: str, key: str) -> str:
    """The first of `candidates` (a name or a list of names) that exists in `header`."""
    names = [candidates] if isinstance(candidates, str) else list(candidates)
    for name in names:
        if name in header:
            return name
    shown = ", ".join(repr(c) for c in header[:40]) + (" ..." if len(header) > 40 else "")
    raise ValueError(f"source {source!r}: none of {names} (for '{key}') is a column of the file. "
                     f"Columns in the file: {shown}")


def load_source(spec: Dict) -> Tuple[pd.DataFrame, Dict]:
    """Load one source into columns [sequence, smiles, protein_name]; returns (df, stats)."""
    for key in ("name", "path"):
        if key not in spec:
            raise ValueError(f"source is missing '{key}': {spec}")
    kind = spec.get("kind", "pairs")
    if kind not in ("pairs", "smiles"):
        raise ValueError(f"unknown source kind {kind!r} (use 'pairs' or 'smiles')")

    if kind == "smiles":
        raw_smiles = [p.smiles for p in read_smiles_only(spec["path"], spec.get("limit"))]
        df = pd.DataFrame({"sequence": "", "smiles": raw_smiles, "protein_name": ""})
        n_read = len(df)
        n_filtered = n_read
    else:
        for key in ("protein_col", "smiles_col"):
            if not spec.get(key):
                raise ValueError(f"pairs source {spec['name']!r} needs '{key}'")
        if (spec.get("min_score") is not None or spec.get("max_score") is not None) and not spec.get("score_col"):
            raise ValueError(f"source {spec['name']!r} sets a score threshold but no 'score_col'")
        csv_kw = dict(sep=spec.get("sep", ","), on_bad_lines=spec.get("on_bad_lines", "skip"))
        if spec.get("no_quotes"):
            csv_kw["quoting"] = 3  # csv.QUOTE_NONE
        header = list(pd.read_csv(spec["path"], nrows=0, **csv_kw).columns)
        name = spec["name"]
        protein_col = _resolve_col(spec["protein_col"], header, name, "protein_col")
        smiles_col = _resolve_col(spec["smiles_col"], header, name, "smiles_col")
        score_col = _resolve_col(spec["score_col"], header, name, "score_col") if spec.get("score_col") else None
        name_col = _resolve_col(spec["name_col"], header, name, "name_col") if spec.get("name_col") else None
        filter_col = _resolve_col(spec["filter_col"], header, name, "filter_col") if spec.get("filter_col") else None
        if filter_col and not (spec.get("filter_contains") or spec.get("filter_equals")):
            raise ValueError(f"source {name!r} has 'filter_col' but neither 'filter_contains' nor 'filter_equals'")
        cols = [c for c in (protein_col, smiles_col, score_col, name_col, filter_col) if c]
        raw = pd.read_csv(
            spec["path"], usecols=list(dict.fromkeys(cols)), dtype=str, nrows=spec.get("limit"),
            low_memory=False, **csv_kw,
        )
        n_read = len(raw)
        keep = pd.Series(True, index=raw.index)
        if filter_col:
            col = raw[filter_col].fillna("")
            if spec.get("filter_equals"):
                keep &= col.str.strip().str.lower() == str(spec["filter_equals"]).strip().lower()
            else:
                keep &= col.str.lower().str.contains(str(spec["filter_contains"]).lower(), regex=False)
        if score_col:
            score = pd.to_numeric(raw[score_col], errors="coerce")
            transform = spec.get("transform")
            if transform == "nM_to_p":
                score = -np.log10(score.where(score > 0) / 1e9)
            elif transform not in (None, "none"):
                raise ValueError(f"unknown transform {transform!r}")
            lo, hi = spec.get("min_score"), spec.get("max_score")
            if lo is None and hi is None:
                raise ValueError(f"source {spec['name']!r} has 'score_col' but no min_score/max_score")
            keep &= score.notna()
            if lo is not None:
                keep &= score >= lo
            if hi is not None:
                keep &= score <= hi
        raw = raw[keep]
        n_filtered = len(raw)
        df = pd.DataFrame({
            "sequence": raw[protein_col],
            "smiles": raw[smiles_col],
            "protein_name": raw[name_col].fillna("") if name_col else "",
        })
        df["sequence"] = df["sequence"].map(_clean_protein)
        df = df.dropna(subset=["sequence"])

    df["smiles"] = _clean_smiles_column(df["smiles"])
    df = df.dropna(subset=["smiles"]).reset_index(drop=True)
    stats = {"kind": kind, "rows_read": int(n_read), "after_score_filter": int(n_filtered),
             "valid_rows": int(len(df))}
    return df, stats


def merge_sources(specs: List[Dict]) -> Tuple[pd.DataFrame, Set[str], Dict]:
    """Load all sources. Returns (deduplicated pairs, SMILES-only set, per-source report)."""
    names = [s.get("name") for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("source names must be unique")
    frames: List[pd.DataFrame] = []
    smiles_only: Set[str] = set()
    report: Dict = {"sources": {}}
    for spec in specs:
        df, stats = load_source(spec)
        report["sources"][spec["name"]] = stats
        if stats["kind"] == "smiles":
            smiles_only.update(df["smiles"])
        else:
            df = df.copy()
            df["sources"] = spec["name"]
            frames.append(df[PAIR_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=PAIR_COLUMNS), smiles_only, report

    allp = pd.concat(frames, ignore_index=True)
    allp["protein_name"] = allp["protein_name"].fillna("")
    merged = allp.groupby(["sequence", "smiles"], as_index=False, sort=True).agg(
        protein_name=("protein_name", lambda s: next((x for x in s if x), "")),
        sources=("sources", lambda s: ",".join(sorted(set(s)))),
    )
    report["pairs_before_dedupe"] = int(len(allp))
    report["pairs_after_dedupe"] = int(len(merged))
    report["pairs_in_multiple_sources"] = int(merged["sources"].str.contains(",").sum())
    return merged[PAIR_COLUMNS], smiles_only, report


# ------------------------------------------------------------------------- splitting
def load_clusters(path: str) -> Dict[str, str]:
    """{cleaned sequence -> cluster id} from a CSV with columns `sequence` and `cluster`
    (see experiments/make_protein_clusters.py)."""
    df = pd.read_csv(path, dtype=str)
    for col in ("sequence", "cluster"):
        if col not in df.columns:
            raise ValueError(f"{path}: needs columns 'sequence' and 'cluster', found {list(df.columns)}")
    out: Dict[str, str] = {}
    for seq, cl in zip(df["sequence"], df["cluster"]):
        seq = _clean_protein(seq)
        if seq and isinstance(cl, str):
            out[seq] = cl
    return out


def cap_per_protein(df: pd.DataFrame, max_per_protein: int, seed: int = 0) -> pd.DataFrame:
    """At most `max_per_protein` rows per protein sequence (random, seeded); 0 = no cap."""
    if not max_per_protein or max_per_protein < 0 or df.empty:
        return df
    shuffled = df.sample(frac=1.0, random_state=seed)
    keep = shuffled.groupby("sequence", sort=False).cumcount() < max_per_protein
    capped = shuffled[keep]
    return capped.sort_index().reset_index(drop=True)


def split_by_protein(
    df: pd.DataFrame, test_frac: float, seed: int = 0, group_by_name: bool = False,
    clusters: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole protein groups. A group = identical sequence, plus (if group_by_name)
    sequences sharing a base gene name, plus (if `clusters` is given) sequences in the same
    cluster, so mutants, variants and homologs stay on one side of the split.

    Without `clusters` this does NOT detect homologous proteins with different names and
    non-identical sequences (orthologs, paralogs); a held-out protein can still have a near-identical
    training twin. Sequences missing from `clusters` are treated as their own cluster.
    At least one group always stays in training."""
    if not 0.0 <= test_frac < 1.0:
        raise ValueError("test_frac must be in [0, 1)")
    seqs = list(dict.fromkeys(df["sequence"]))
    idx = {s: i for i, s in enumerate(seqs)}
    parent = list(range(len(seqs)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if group_by_name and "protein_name" in df.columns:
        first_by_base: Dict[str, int] = {}
        for seq, name in df[["sequence", "protein_name"]].drop_duplicates().itertuples(index=False):
            base = base_protein_name(name) if isinstance(name, str) and name.strip() else ""
            if not base:
                continue
            i = idx[seq]
            if base in first_by_base:
                parent[find(i)] = find(first_by_base[base])
            else:
                first_by_base[base] = i

    if clusters:
        first_by_cluster: Dict[str, int] = {}
        for seq in seqs:
            cl = clusters.get(seq)
            if cl is None:
                continue
            if cl in first_by_cluster:
                parent[find(idx[seq])] = find(first_by_cluster[cl])
            else:
                first_by_cluster[cl] = idx[seq]

    groups: Dict[int, List[str]] = {}
    for s, i in idx.items():
        groups.setdefault(find(i), []).append(s)
    order = sorted(groups)
    random.Random(seed).shuffle(order)

    target = int(round(test_frac * len(seqs)))
    test_groups: List[int] = []
    n = 0
    for g in order:
        if n >= target or len(test_groups) >= len(order) - 1:
            break
        test_groups.append(g)
        n += len(groups[g])
    test_seqs = {s for g in test_groups for s in groups[g]}
    is_test = df["sequence"].isin(test_seqs)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


# ---------------------------------------------------------------------------- driver
def merge_and_split(
    specs: List[Dict],
    out_dir: str,
    test_frac: float = 0.1,
    seed: int = 0,
    group_by_name: bool = False,
    exclude_test_ligands: bool = True,
    cluster_file: Optional[str] = None,
    max_per_protein: int = 0,
) -> Dict:
    """Run the full merge and write pairs_train.csv, pairs_test.csv, smiles_pretrain.smi,
    smiles_vocab.json and merge_report.json into `out_dir`. Returns the report."""
    os.makedirs(out_dir, exist_ok=True)
    merged, smiles_only, report = merge_sources(specs)
    clusters = load_clusters(cluster_file) if cluster_file else None
    train_df, test_df = split_by_protein(merged, test_frac, seed, group_by_name, clusters)
    n_unclustered = int(sum(1 for q in set(merged["sequence"]) if clusters is not None and q not in clusters))

    test_smiles: Set[str] = set(test_df["smiles"])
    n_removed_train = 0
    if exclude_test_ligands and test_smiles:
        mask = train_df["smiles"].isin(test_smiles)
        n_removed_train = int(mask.sum())
        train_df = train_df[~mask].reset_index(drop=True)
        smiles_only -= test_smiles

    pretrain = set(smiles_only) | set(train_df["smiles"])
    if exclude_test_ligands:
        pretrain -= test_smiles
    pretrain_list = sorted(pretrain)

    vocab_tokens = set()
    for s in list(pretrain_list) + list(test_smiles):
        try:
            vocab_tokens.update(tokenize_smiles(s))
        except ValueError:
            continue  # untokenizable strings are dropped later by clean_pairs
    vocab = Vocab.from_tokens([vocab_tokens])

    n_before_cap = len(train_df)
    train_df = cap_per_protein(train_df, max_per_protein, seed)  # after pre-training set: it keeps every ligand

    train_df.to_csv(os.path.join(out_dir, "pairs_train.csv"), index=False)
    test_df.to_csv(os.path.join(out_dir, "pairs_test.csv"), index=False)
    with open(os.path.join(out_dir, "smiles_pretrain.smi"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(pretrain_list) + ("\n" if pretrain_list else ""))
    vocab.save(os.path.join(out_dir, "smiles_vocab.json"))

    report.update({
        "test_frac": test_frac, "seed": seed, "group_by_name": group_by_name,
        "exclude_test_ligands": exclude_test_ligands,
        "cluster_file": cluster_file, "proteins_not_in_cluster_file": n_unclustered,
        "max_per_protein": max_per_protein, "train_pairs_removed_by_cap": int(n_before_cap - len(train_df)),
        "train_pairs": int(len(train_df)), "test_pairs": int(len(test_df)),
        "train_proteins": int(train_df["sequence"].nunique()),
        "test_proteins": int(test_df["sequence"].nunique()),
        "train_pairs_removed_for_test_ligand_overlap": n_removed_train,
        "pretrain_smiles": len(pretrain_list), "vocab_size": len(vocab),
    })
    with open(os.path.join(out_dir, "merge_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge datasets into leakage-aware training files")
    p.add_argument("--config", required=True, help="JSON file with a 'sources' list")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--test-frac", type=float, default=0.1, help="fraction of proteins held out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group-by-name", action="store_true",
                   help="also keep proteins that share a base gene name together")
    p.add_argument("--cluster-file", help="CSV (sequence, cluster) from experiments/make_protein_clusters.py: "
                                          "whole clusters go to train or test (homology-aware split)")
    p.add_argument("--max-per-protein", type=int, default=0,
                   help="cap training pairs per protein (0 = no cap)")
    p.add_argument("--keep-test-ligands", action="store_true",
                   help="do NOT remove test-set ligands from training data (weaker evaluation)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as fh:
        specs = json.load(fh)["sources"]
    report = merge_and_split(
        specs, args.out_dir, args.test_frac, args.seed, args.group_by_name,
        exclude_test_ligands=not args.keep_test_ligands,
        cluster_file=args.cluster_file, max_per_protein=args.max_per_protein,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
