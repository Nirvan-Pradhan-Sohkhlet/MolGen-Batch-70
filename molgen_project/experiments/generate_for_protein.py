"""Generate molecules for ONE protein sequence you supply and score them, after checking that the
protein is not similar to anything the model was trained on.

    python experiments/generate_for_protein.py --run-dir runs/final \\
        --train-csv data/merged_final/pairs_train.csv --esm-model $HOME/models/esm2_150M \\
        --fasta my_protein.fasta --name MyProtein --out-dir experiments/results/custom_protein

The protein can be given as --protein SEQUENCE, --fasta FILE, or --random-length N (a random sequence
with natural amino-acid frequencies; this is NOT a real protein, so ESM-2 sees something unnatural
and the result mainly shows how the model behaves on unfamiliar input).

Similarity gate: the 3-mer cosine similarity of the sequence to every training protein is computed
(the same proxy the leakage controls use). If the highest value is >= --max-similarity (default 0.5)
the script stops and names the closest training protein; --force runs anyway and marks the result.

Scores (no binding is predicted; these are properties of the generated molecules):
  validity, uniqueness   parse as molecules / distinct among the valid ones
  novelty                not in the training or pre-training SMILES (exact match)
  drug_like, mean QED    molgen default drug-likeness filters; QED drug-likeness score 0-1
  mean SA, ring_sane     synthetic accessibility (1 easy - 10 hard); no odd rings
  lipinski_ok            at most one Lipinski violation
Everything is also computed for the SAME model with NO protein ("empty"), so you can see what the
protein changed. "sim_to_neighbor_binders" is the mean best Tanimoto of each generated molecule to the
known binders of the most similar training protein; compare protein vs empty.

Outputs (in --out-dir): custom_protein_summary.json, custom_protein_molecules.csv and
custom_protein_grid.png (top 12 novel, drug-like molecules by QED, similar ones skipped).
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from make_external_test import _kmer_matrix, _vocab  # noqa: E402
from molgen.chem import evaluate_smiles, is_drug_like  # noqa: E402
from molgen.data import read_fasta_sequence  # noqa: E402
from molgen.generate import load_checkpoint, sample_smiles  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_FREQ = [8.25, 1.37, 5.45, 6.75, 3.86, 7.07, 2.27, 5.96, 5.84, 9.66,
           2.42, 4.06, 4.70, 3.93, 5.53, 6.56, 5.34, 6.87, 1.08, 2.92]


def read_set(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def nearest_training_protein(query, ref_df):
    """(similarity, name, sequence) of the training protein closest to `query` by 3-mer cosine."""
    seqs = list(ref_df["sequence"].drop_duplicates())
    if query in set(seqs):
        i = seqs.index(query)
        return 1.0, _name(ref_df, seqs[i]), seqs[i]
    vocab = _vocab([query], seqs)
    sims = _kmer_matrix(seqs, vocab) @ _kmer_matrix([query], vocab)[0]
    i = int(np.argmax(sims))
    return float(sims[i]), _name(ref_df, seqs[i]), seqs[i]


def _name(df, seq):
    if "protein_name" in df.columns:
        n = df.loc[df["sequence"] == seq, "protein_name"].dropna()
        if len(n):
            return str(n.iloc[0])
    return "(unnamed)"


def score(raw, ref):
    """Metrics for a list of raw SMILES plus the per-molecule table of the valid, unique ones."""
    evals, seen, valid = [], set(), 0
    for s in raw:
        e = evaluate_smiles(s)
        if e is None:
            continue
        valid += 1
        if e["smiles"] not in seen:
            seen.add(e["smiles"])
            evals.append(e)
    n = len(raw)
    m = {"n_generated": n, "validity": valid / n if n else 0.0,
         "uniqueness": len(evals) / valid if valid else 0.0}
    if evals:
        m["novelty"] = sum(e["smiles"] not in ref for e in evals) / len(evals)
        m["drug_like"] = sum(is_drug_like(e) for e in evals) / len(evals)
        m["mean_qed"] = float(np.mean([e["qed"] for e in evals]))
        sa = [e["sa_score"] for e in evals if e["sa_score"] is not None]
        m["mean_sa"] = float(np.mean(sa)) if sa else None
        m["ring_sane"] = sum(bool(e["ring_sane"]) for e in evals) / len(evals)
        m["lipinski_ok"] = sum(e["lipinski_violations"] <= 1 for e in evals) / len(evals)
    else:
        m.update(novelty=0.0, drug_like=0.0, mean_qed=0.0, mean_sa=None, ring_sane=0.0, lipinski_ok=0.0)
    return m, evals


def mean_best_tanimoto(smiles, binders):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    bf = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(b) for b in binders) if m is not None]
    if not bf or not smiles:
        return None
    vals = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            vals.append(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), bf)))
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="run directory with best.pt and train_smiles.txt")
    ap.add_argument("--train-csv", required=True, help="pairs_train.csv the model was trained on (sequence, smiles)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--protein", help="amino-acid sequence (one letter codes)")
    g.add_argument("--fasta", help="FASTA file with one sequence")
    g.add_argument("--random-length", type=int, help="make a random sequence of this length (not a real protein)")
    ap.add_argument("--name", default="query", help="label used in the outputs")
    ap.add_argument("--max-similarity", type=float, default=0.5, help="refuse proteins at or above this 3-mer cosine")
    ap.add_argument("--force", action="store_true", help="run even if the protein is similar to the training set")
    ap.add_argument("--esm-model", default=None, help="local ESM-2 directory (ESM-conditioned runs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="experiments/results/custom_protein")
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--n-molecules", type=int, default=12, help="molecules in the grid image")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if a.protein:
        seq = a.protein
    elif a.fasta:
        seq = read_fasta_sequence(a.fasta)
    else:
        rng = random.Random(a.seed)
        seq = "".join(rng.choices(AA, weights=AA_FREQ, k=a.random_length))
        print("NOTE: this is a random sequence, not a real protein. ESM-2 has never seen anything like it, "
              "so read the scores as 'model on unfamiliar input', not as a prediction for a target.")
    seq = "".join(seq.split()).upper()
    bad = sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWYXBZUO"))
    if len(seq) < 30 or bad:
        raise SystemExit(f"not a usable protein sequence (length {len(seq)}, bad characters {bad}); "
                         "give at least 30 amino acids in one-letter code")

    ref_df = pd.read_csv(a.train_csv, dtype=str).dropna(subset=["sequence", "smiles"])
    sim, nn_name, nn_seq = nearest_training_protein(seq, ref_df)
    n_train = ref_df["sequence"].nunique()
    print(f"protein '{a.name}': {len(seq)} residues. Closest of {n_train} training proteins: "
          f"{nn_name} (3-mer cosine {sim:.3f}; limit {a.max_similarity})")
    similar = sim >= a.max_similarity
    if similar and not a.force:
        print("STOPPED: this protein is similar to a training protein, so a good score would not show "
              "generalisation. Pick a different protein, or add --force to run anyway (the result is then "
              "labelled as similar).")
        sys.exit(2)
    if similar:
        print("WARNING: running with --force; the protein is SIMILAR to the training set.")

    model, pv, sv = load_checkpoint(os.path.join(a.run_dir, "best.pt"), device)
    ref = read_set(os.path.join(a.run_dir, "train_smiles.txt")) | \
        read_set(os.path.join(a.run_dir, "pretrain", "train_smiles.txt"))

    def gen(protein):
        return sample_smiles(model, pv, sv, protein, a.n_samples, temperature=a.temperature, top_k=a.top_k,
                             batch_size=100, seed=a.seed, esm_model=a.esm_model, esm_cache_path=None)

    m_own, ev_own = score(gen(seq), ref)
    m_empty, ev_empty = score(gen(""), ref)
    binders = list(ref_df.loc[ref_df["sequence"] == nn_seq, "smiles"].drop_duplicates())[:300]
    m_own["sim_to_neighbor_binders"] = mean_best_tanimoto([e["smiles"] for e in ev_own], binders)
    m_empty["sim_to_neighbor_binders"] = mean_best_tanimoto([e["smiles"] for e in ev_empty], binders)

    keys = ["validity", "uniqueness", "novelty", "drug_like", "mean_qed", "mean_sa", "ring_sane",
            "lipinski_ok", "sim_to_neighbor_binders"]
    print(f"\n{'metric':26s}{'this protein':>14s}{'no protein':>14s}")
    for k in keys:
        f = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"{k:26s}{f(m_own[k]):>14s}{f(m_empty[k]):>14s}")
    print(f"(each from {a.n_samples} sampled strings; sim_to_neighbor_binders is vs known binders of {nn_name})")

    # molecules table and grid
    df = pd.DataFrame(ev_own)
    df.insert(0, "novel", ~df["smiles"].isin(ref))
    cols = ["smiles", "novel", "qed", "sa_score", "mol_wt", "logp", "hbd", "hba", "tpsa", "lipinski_violations", "ring_sane"]
    df[cols].round(3).sort_values("qed", ascending=False).to_csv(
        os.path.join(a.out_dir, "custom_protein_molecules.csv"), index=False)
    cand = sorted([e for e in ev_own if e["smiles"] not in ref and is_drug_like(e) and e["sa_score"] is not None],
                  key=lambda e: -e["qed"])
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    picked, fps = [], []
    for e in cand:
        fp = fpg.GetFingerprint(Chem.MolFromSmiles(e["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, f) < 0.5 for f in fps):
            picked.append(e)
            fps.append(fp)
        if len(picked) == a.n_molecules:
            break
    if picked:
        opts = Draw.MolDrawOptions()
        opts.legendFontSize = 22
        opts.bondLineWidth = 2
        img = Draw.MolsToGridImage([Chem.MolFromSmiles(e["smiles"]) for e in picked], molsPerRow=4,
                                   subImgSize=(480, 360), drawOptions=opts,
                                   legends=[f"{i + 1}. {a.name[:16]} | QED {e['qed']:.2f} | SA {e['sa_score']:.1f}"
                                            for i, e in enumerate(picked)])
        img.save(os.path.join(a.out_dir, "custom_protein_grid.png"))
    else:
        print("no novel drug-like molecule to draw; raise --n-samples")

    summary = {"protein_name": a.name, "length": len(seq), "nearest_training_protein": nn_name,
               "similarity_to_training": round(sim, 4), "max_similarity": a.max_similarity,
               "similar_to_training": bool(similar), "this_protein": m_own, "no_protein": m_empty,
               "n_samples": a.n_samples, "temperature": a.temperature, "top_k": a.top_k, "seed": a.seed}
    with open(os.path.join(a.out_dir, "custom_protein_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("saved to", a.out_dir)


if __name__ == "__main__":
    main()
