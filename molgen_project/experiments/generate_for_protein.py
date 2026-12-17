"""Generate molecules for one or MANY protein sequences you supply and score them, after checking that
each protein is not similar to anything the model was trained on.

    python experiments/generate_for_protein.py --run-dir runs/final \\
        --train-csv data/merged_final/pairs_train.csv --esm-model $HOME/models/esm2_150M \\
        --fasta six_unseen_proteins.fasta --out-dir experiments/results/custom_proteins

Proteins can be given as --protein SEQUENCE (with --name), --fasta FILE (any number of records),
--proteins-csv FILE (columns: sequence, optional name) or --random-length N (a random sequence with
natural amino-acid frequencies; NOT a real protein). The options can be combined.

NOTHING IS EVER OVERWRITTEN. Every protein of every run is appended as one row to a single results file
(--results-file, default <out-dir>/custom_protein_results.csv; created with a header if it does not exist,
appended to otherwise), and its molecules/figure go in their own new folder <out-dir>/<name>_<run id>/.
A protein that fails the similarity gate is also logged (status skipped_similar) so the log is complete;
it does not count as a scored protein. Run the script as many times as you like to build up the file.

Similarity gate: the 3-mer cosine similarity of the sequence to every training protein is computed
(the same proxy the leakage controls use). If the highest value is >= --max-similarity (default 0.5)
that protein is skipped (and logged) with the closest training protein named; --force runs it anyway and
marks the result.

Scores (no binding is predicted; these are properties of the generated molecules):
  validity, uniqueness   parse as molecules / distinct among the valid ones
  novelty                not in the training or pre-training SMILES (exact match)
  drug_like, mean QED    molgen default drug-likeness filters; QED drug-likeness score 0-1
  mean SA, ring_sane     synthetic accessibility (1 easy - 10 hard); no odd rings
  lipinski_ok            at most one Lipinski violation
Everything is also computed for the SAME model with NO protein ("empty"), so you can see what the
protein changed. "sim_to_neighbor_binders" is the mean best Tanimoto of each generated molecule to the
known binders of the most similar training protein; compare protein vs empty.

Outputs:
  --results-file (one file, append-only)  one row per protein: name, sequence, nearest training protein,
        similarity, status, every score for the protein (plain names) and for no protein (empty_ prefix),
        the settings used, the top novel drug-like SMILES with their QED, and the path of the folder below
  <out-dir>/<name>_<run id>/              custom_protein_summary.json, custom_protein_molecules.csv and
        custom_protein_grid.png (top 12 novel, drug-like molecules by QED, similar ones skipped)
"""
import argparse
import csv
import datetime
import json
import os
import random
import re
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


METRIC_KEYS = ["validity", "uniqueness", "novelty", "drug_like", "mean_qed", "mean_sa", "ring_sane",
               "lipinski_ok", "sim_to_neighbor_binders"]
RESULT_COLUMNS = (["run_id", "timestamp", "protein_name", "length", "sequence", "status",
                   "nearest_training_protein", "similarity_to_training", "max_similarity", "similar_to_training"]
                  + METRIC_KEYS + ["empty_" + k for k in METRIC_KEYS]
                  + ["n_samples", "temperature", "top_k", "seed", "run_dir", "top_smiles", "top_qed", "output_dir"])


def read_fasta_records(path):
    """[(name, sequence)] for every record of a FASTA file. The name is the header line; a file with no
    header is one record called 'query'."""
    recs, name, buf = [], None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf)))
                name, buf = (line[1:].strip() or f"protein_{len(recs) + 1}"), []
            else:
                buf.append(line)
    if name is not None:
        recs.append((name, "".join(buf)))
    elif buf:
        recs.append(("query", "".join(buf)))
    return recs


def clean_sequence(seq):
    return "".join(str(seq).split()).upper()


def slugify(name, maxlen=40):
    return (re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "protein")[:maxlen]


def append_row(path, row):
    """Append one row to the results CSV, writing the header only when the file is new. An existing
    file keeps ITS header (extra keys are dropped, missing ones left empty), so old rows are never touched."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    columns = RESULT_COLUMNS
    if not new:
        with open(path, encoding="utf-8", newline="") as fh:
            columns = next(csv.reader(fh))
    with open(path, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


def collect_queries(a):
    """All requested proteins as [(name, sequence)], identical sequences dropped."""
    q = []
    if a.protein:
        q.append((a.name or "query", a.protein))
    if a.fasta:
        q += read_fasta_records(a.fasta)
    if a.proteins_csv:
        df = pd.read_csv(a.proteins_csv, dtype=str)
        if "sequence" not in df.columns:
            raise SystemExit("--proteins-csv needs a 'sequence' column (and optionally a 'name' column)")
        for i, r in df.iterrows():
            nm = r.get("name") if "name" in df.columns and isinstance(r.get("name"), str) else f"protein_{i + 1}"
            q.append((nm, r["sequence"]))
    if a.random_length:
        rng = random.Random(a.seed)
        for i in range(a.n_random):
            q.append((f"random_{a.random_length}_{i + 1}",
                      "".join(rng.choices(AA, weights=AA_FREQ, k=a.random_length))))
        print("NOTE: random sequences are not real proteins. ESM-2 has never seen anything like them, "
              "so read their scores as 'model on unfamiliar input', not as a prediction for a target.")
    out, seen = [], set()
    for name, seq in q:
        seq = clean_sequence(seq)
        if seq in seen:
            print(f"skipping duplicate sequence ({name})")
            continue
        seen.add(seq)
        out.append((name, seq))
    return out


def save_molecules(a, ev_own, ref, out_dir, name):
    """Write the molecule table and grid; return the picked [(smiles, qed)]."""
    df = pd.DataFrame(ev_own)
    if not len(df):
        return []
    df.insert(0, "novel", ~df["smiles"].isin(ref))
    cols = ["smiles", "novel", "qed", "sa_score", "mol_wt", "logp", "hbd", "hba", "tpsa", "lipinski_violations", "ring_sane"]
    df[cols].round(3).sort_values("qed", ascending=False).to_csv(
        os.path.join(out_dir, "custom_protein_molecules.csv"), index=False)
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
                                   legends=[f"{i + 1}. {name[:16]} | QED {e['qed']:.2f} | SA {e['sa_score']:.1f}"
                                            for i, e in enumerate(picked)])
        img.save(os.path.join(out_dir, "custom_protein_grid.png"))
    else:
        print("  no novel drug-like molecule to draw; raise --n-samples")
    return [(e["smiles"], e["qed"]) for e in picked]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="run directory with best.pt and train_smiles.txt")
    ap.add_argument("--train-csv", required=True, help="pairs_train.csv the model was trained on (sequence, smiles)")
    ap.add_argument("--protein", help="one amino-acid sequence (one letter codes); label it with --name")
    ap.add_argument("--name", default=None, help="label for --protein")
    ap.add_argument("--fasta", help="FASTA file; every record is run")
    ap.add_argument("--proteins-csv", help="CSV with a 'sequence' column and an optional 'name' column")
    ap.add_argument("--random-length", type=int, help="also make random sequences of this length (not real proteins)")
    ap.add_argument("--n-random", type=int, default=1, help="how many random sequences with --random-length")
    ap.add_argument("--max-similarity", type=float, default=0.5, help="skip proteins at or above this 3-mer cosine")
    ap.add_argument("--force", action="store_true", help="run proteins even if similar to the training set")
    ap.add_argument("--esm-model", default=None, help="local ESM-2 directory (ESM-conditioned runs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="experiments/results/custom_proteins")
    ap.add_argument("--results-file", default=None,
                    help="the ONE append-only CSV all proteins are logged to (default <out-dir>/custom_protein_results.csv)")
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--n-molecules", type=int, default=12, help="molecules in each grid image / top_smiles list")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if not (a.protein or a.fasta or a.proteins_csv or a.random_length):
        ap.error("give at least one of --protein, --fasta, --proteins-csv, --random-length")
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    results_file = a.results_file or os.path.join(a.out_dir, "custom_protein_results.csv")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    queries = collect_queries(a)
    bad_all = []
    for name, seq in queries:
        bad = sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWYXBZUO"))
        if len(seq) < 30 or bad:
            bad_all.append(f"{name}: length {len(seq)}, bad characters {bad}")
    if bad_all:
        raise SystemExit("not usable protein sequences (need at least 30 amino acids, one-letter code):\n  "
                         + "\n  ".join(bad_all))

    ref_df = pd.read_csv(a.train_csv, dtype=str).dropna(subset=["sequence", "smiles"])
    n_train = ref_df["sequence"].nunique()
    model, pv, sv = load_checkpoint(os.path.join(a.run_dir, "best.pt"), device)
    ref = read_set(os.path.join(a.run_dir, "train_smiles.txt")) | \
        read_set(os.path.join(a.run_dir, "pretrain", "train_smiles.txt"))

    def gen(protein):
        return sample_smiles(model, pv, sv, protein, a.n_samples, temperature=a.temperature, top_k=a.top_k,
                             batch_size=100, seed=a.seed, esm_model=a.esm_model, esm_cache_path=None)

    m_empty0, ev_empty = None, None   # the no-protein control is the same for every protein: sample it once
    n_ok = n_skipped = 0
    print(f"{len(queries)} protein(s) to process; results are appended to {results_file}")
    for idx, (name, seq) in enumerate(queries, 1):
        sim, nn_name, nn_seq = nearest_training_protein(seq, ref_df)
        similar = sim >= a.max_similarity
        print(f"\n[{idx}/{len(queries)}] '{name}': {len(seq)} residues. Closest of {n_train} training proteins: "
              f"{nn_name} (3-mer cosine {sim:.3f}; limit {a.max_similarity})")
        row = {"run_id": run_id, "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
               "protein_name": name, "length": len(seq), "sequence": seq,
               "nearest_training_protein": nn_name, "similarity_to_training": round(sim, 4),
               "max_similarity": a.max_similarity, "similar_to_training": bool(similar),
               "n_samples": a.n_samples, "temperature": a.temperature, "top_k": a.top_k, "seed": a.seed,
               "run_dir": a.run_dir}
        if similar and not a.force:
            print("  SKIPPED: similar to a training protein, so a good score would not show generalisation. "
                  "Use a different protein, or --force to run it anyway (it is then labelled similar).")
            row["status"] = "skipped_similar"
            append_row(results_file, row)
            n_skipped += 1
            continue
        if similar:
            print("  WARNING: running with --force; the protein is SIMILAR to the training set.")

        m_own, ev_own = score(gen(seq), ref)
        if m_empty0 is None:
            m_empty0, ev_empty = score(gen(""), ref)
        m_empty = dict(m_empty0)
        binders = list(ref_df.loc[ref_df["sequence"] == nn_seq, "smiles"].drop_duplicates())[:300]
        m_own["sim_to_neighbor_binders"] = mean_best_tanimoto([e["smiles"] for e in ev_own], binders)
        m_empty["sim_to_neighbor_binders"] = mean_best_tanimoto([e["smiles"] for e in ev_empty], binders)

        print(f"  {'metric':26s}{'this protein':>14s}{'no protein':>14s}")
        for k in METRIC_KEYS:
            f = lambda v: "n/a" if v is None else f"{v:.3f}"
            print(f"  {k:26s}{f(m_own[k]):>14s}{f(m_empty[k]):>14s}")

        out_dir = os.path.join(a.out_dir, f"{slugify(name)}_{run_id}")
        os.makedirs(out_dir, exist_ok=False)
        picked = save_molecules(a, ev_own, ref, out_dir, name)
        summary = {"protein_name": name, "length": len(seq), "nearest_training_protein": nn_name,
                   "similarity_to_training": round(sim, 4), "max_similarity": a.max_similarity,
                   "similar_to_training": bool(similar), "this_protein": m_own, "no_protein": m_empty,
                   "n_samples": a.n_samples, "temperature": a.temperature, "top_k": a.top_k, "seed": a.seed}
        with open(os.path.join(out_dir, "custom_protein_summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)

        row.update({k: m_own.get(k) for k in METRIC_KEYS})
        row.update({"empty_" + k: m_empty.get(k) for k in METRIC_KEYS})
        row.update({"status": "ok_similar_forced" if similar else "ok", "output_dir": out_dir,
                    "top_smiles": ";".join(s for s, _ in picked),
                    "top_qed": ";".join(f"{q:.3f}" for _, q in picked)})
        append_row(results_file, row)
        n_ok += 1
        print(f"  logged to {results_file}; files in {out_dir}")

    print(f"\nthis run: {n_ok} protein(s) scored, {n_skipped} skipped as similar. All rows so far in {results_file}:")
    if os.path.exists(results_file):
        done = pd.read_csv(results_file, dtype=str)
        ok_total = int(done["status"].str.startswith("ok").sum())
        print(f"  {len(done)} rows, {ok_total} scored proteins ({done.loc[done['status'].str.startswith('ok'), 'protein_name'].nunique()} distinct)")
    if n_ok == 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
