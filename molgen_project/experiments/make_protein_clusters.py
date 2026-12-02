"""Cluster the proteins of a pairs CSV by sequence similarity, for a homology-aware split.

Why: splitting by identical sequence / gene name still lets a near-identical twin of a held-out
protein (a mutant, an ortholog, a paralog) sit in training, which inflates every result. Clustering at
30-40% identity and keeping each cluster on one side of the split removes that leak.

Output: CSV with columns `sequence,cluster` for `molgen.merge --cluster-file` and
`experiments/run_experiment.py --cluster-file`.

Two methods:
  mmseqs   (default if the `mmseqs` program is on PATH): MMseqs2 easy-cluster. Recommended.
           Install on the HPC with conda: `conda install -c bioconda mmseqs2`.
  kmer     Pure-Python fallback: greedy clustering by 3-mer cosine similarity (--kmer-threshold).
           Only a rough proxy for sequence identity, and O(N x clusters); fine up to ~20k proteins.

Usage:
  python experiments/make_protein_clusters.py --csv data/merged/pairs_train.csv --out data/protein_clusters.csv
  python experiments/make_protein_clusters.py --csv all_pairs.csv --min-seq-id 0.3 --coverage 0.8
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from molgen.baselines import kmer_cosine, kmer_profile  # noqa: E402


def parse_mmseqs_clusters(tsv_path: str, id_to_seq: Dict[str, str]) -> Dict[str, str]:
    """`<prefix>_cluster.tsv` has two columns per line: representative id, member id."""
    out: Dict[str, str] = {}
    with open(tsv_path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            rep, member = parts[0], parts[1]
            if member in id_to_seq:
                out[id_to_seq[member]] = rep
    return out


def cluster_mmseqs(seqs: List[str], min_seq_id: float, coverage: float, threads: int) -> Dict[str, str]:
    id_to_seq = {f"p{i}": s for i, s in enumerate(seqs)}
    with tempfile.TemporaryDirectory() as tmp:
        fasta = os.path.join(tmp, "in.fasta")
        with open(fasta, "w") as fh:
            for pid, s in id_to_seq.items():
                fh.write(f">{pid}\n{s}\n")
        prefix = os.path.join(tmp, "res")
        cmd = ["mmseqs", "easy-cluster", fasta, prefix, os.path.join(tmp, "tmp"),
               "--min-seq-id", str(min_seq_id), "-c", str(coverage), "--threads", str(threads)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return parse_mmseqs_clusters(prefix + "_cluster.tsv", id_to_seq)


def cluster_kmer(seqs: List[str], threshold: float, k: int = 3) -> Dict[str, str]:
    """Greedy: longest sequences first become cluster centres; a sequence joins the first centre
    whose k-mer cosine similarity is >= threshold, else founds a new cluster."""
    order = sorted(seqs, key=len, reverse=True)
    centres: List[tuple] = []  # (cluster id, profile)
    out: Dict[str, str] = {}
    for s in order:
        prof = kmer_profile(s, k)
        for cid, cprof in centres:
            if kmer_cosine(prof, cprof) >= threshold:
                out[s] = cid
                break
        else:
            cid = f"c{len(centres)}"
            centres.append((cid, prof))
            out[s] = cid
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="pairs CSV with a `sequence` column")
    ap.add_argument("--out", default="protein_clusters.csv")
    ap.add_argument("--method", choices=["auto", "mmseqs", "kmer"], default="auto")
    ap.add_argument("--min-seq-id", type=float, default=0.3, help="mmseqs identity threshold")
    ap.add_argument("--coverage", type=float, default=0.8, help="mmseqs alignment coverage")
    ap.add_argument("--kmer-threshold", type=float, default=0.5, help="kmer cosine threshold")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    seqs = sorted(set(pd.read_csv(a.csv, usecols=["sequence"], dtype=str)["sequence"].dropna()))
    method = a.method
    if method == "auto":
        method = "mmseqs" if shutil.which("mmseqs") else "kmer"
    print(f"{len(seqs)} unique proteins; clustering with {method}")
    if method == "mmseqs":
        if not shutil.which("mmseqs"):
            sys.exit("mmseqs not found on PATH (conda install -c bioconda mmseqs2), or use --method kmer")
        clusters = cluster_mmseqs(seqs, a.min_seq_id, a.coverage, a.threads)
    else:
        if len(seqs) > 30000:
            print("warning: the k-mer fallback is slow above ~20-30k proteins; prefer mmseqs")
        clusters = cluster_kmer(seqs, a.kmer_threshold)
    df = pd.DataFrame({"sequence": list(clusters), "cluster": list(clusters.values())})
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} proteins in {df['cluster'].nunique()} clusters")


if __name__ == "__main__":
    main()
