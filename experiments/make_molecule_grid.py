"""Draw a labelled grid of generated molecules from a trained molgen model.

Used for the interim-review slide. Run after `experiments/run_experiment.py` has produced a
run directory (best.pt, train_smiles.txt and, for staged runs, pretrain/train_smiles.txt):

    python experiments/make_molecule_grid.py --run-dir runs/staged \\
        --pairs-csv data/kinase_binders.csv --out-dir experiments/results/molecule_grid

Selection (what the grid shows is NOT a random sample):
  1. sample N molecules for each of a few held-out proteins (same split as run_experiment.py);
  2. keep molecules that are valid and unique, absent from the training and pre-training sets
     (exact match only), drug-like by the molgen default filters, and ring-sane (below);
  3. take up to 12 by descending QED, skipping any molecule with Tanimoto >= 0.5 to one already
     picked, so the grid shows variety.

Ring-sanity rule: RDKit accepts, and QED does not penalise, some chemically odd rings that the
model produces. A molecule is rejected if it has a ring of more than 7 atoms, a double or aromatic
bond inside a 3- or 4-membered ring (cyclopropene, cyclobutadiene, aromatic azetes), or an
aromatic ring that is not 5- or 6-membered. This is a coarse screen, not a stability check.

Outputs (in --out-dir): generated_molecules_grid.png, generated_molecules_grid.csv and
generated_molecules_grid_stats.json (counts after each filtering stage).
"""
import argparse
import json
import os
import random
import sys

import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molgen.chem import evaluate_smiles, is_drug_like  # noqa: E402  (ring_sane lives in molgen.chem too)
from molgen.generate import load_checkpoint, sample_smiles  # noqa: E402
from molgen.merge import split_by_protein  # noqa: E402


def read_set(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="run directory containing best.pt and train_smiles.txt")
    ap.add_argument("--pairs-csv", required=True, help="kinase_binders.csv (columns: sequence, smiles[, protein_name])")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-proteins", type=int, default=3, help="held-out proteins to sample for")
    ap.add_argument("--n-samples", type=int, default=300, help="samples per protein")
    ap.add_argument("--n-molecules", type=int, default=12, help="molecules in the grid (multiple of 4 looks best)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)

    model, pv, sv = load_checkpoint(os.path.join(args.run_dir, "best.pt"), "cpu")
    ref = read_set(os.path.join(args.run_dir, "train_smiles.txt"))
    ref |= read_set(os.path.join(args.run_dir, "pretrain", "train_smiles.txt"))

    # same held-out split and protein ordering as experiments/run_experiment.py
    df = pd.read_csv(args.pairs_csv, dtype=str).dropna(subset=["sequence", "smiles"])
    if "protein_name" not in df.columns:
        df["protein_name"] = ""
    df["protein_name"] = df["protein_name"].fillna("")
    _, test_df = split_by_protein(df, 0.1, args.seed, group_by_name=True)
    prots = [(g["protein_name"].iloc[0] or "protein", seq)
             for seq, g in test_df.groupby("sequence") if g["smiles"].nunique() >= 20]
    random.Random(args.seed).shuffle(prots)
    prots = prots[: args.n_proteins]
    if not prots:
        raise SystemExit("no held-out protein with at least 20 known binders")
    print("held-out proteins used:", [p[0] for p in prots])

    raw = []
    for _, seq in prots:
        raw += sample_smiles(model, pv, sv, seq, args.n_samples, temperature=args.temperature,
                             top_k=args.top_k, batch_size=100, seed=args.seed)

    stats = {"proteins": [p[0] for p in prots], "sampled": len(raw)}
    evals, seen = [], set()
    for s in raw:
        e = evaluate_smiles(s)
        if e is not None and e["smiles"] not in seen:
            seen.add(e["smiles"])
            evals.append(e)
    stats["valid_unique"] = len(evals)
    evals = [e for e in evals if e["smiles"] not in ref]
    stats["novel"] = len(evals)
    evals = [e for e in evals if is_drug_like(e, require_ring_sane=False) and e["sa_score"] is not None]
    stats["novel_drug_like"] = len(evals)
    evals = [e for e in evals if e["ring_sane"]]
    stats["novel_drug_like_ring_sane"] = len(evals)
    evals.sort(key=lambda e: -e["qed"])

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    picked, fps = [], []
    for e in evals:
        fp = gen.GetFingerprint(Chem.MolFromSmiles(e["smiles"]))
        if all(DataStructs.TanimotoSimilarity(fp, f) < 0.5 for f in fps):
            picked.append(e)
            fps.append(fp)
        if len(picked) == args.n_molecules:
            break
    stats["picked"] = len(picked)
    print(json.dumps(stats))
    if not picked:
        raise SystemExit("no molecule passed all filters; sample more or relax the filters")
    if len(picked) < args.n_molecules:
        print(f"WARNING: only {len(picked)} diverse molecules available")

    mols = [Chem.MolFromSmiles(e["smiles"]) for e in picked]
    legends = [f"{i + 1}.  QED {e['qed']:.2f}  |  SA {e['sa_score']:.1f}" for i, e in enumerate(picked)]
    opts = Draw.MolDrawOptions()
    opts.legendFontSize = 22
    opts.bondLineWidth = 2
    opts.padding = 0.08
    img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(480, 360), legends=legends, drawOptions=opts)
    img.save(os.path.join(args.out_dir, "generated_molecules_grid.png"))

    cols = ["smiles", "qed", "sa_score", "mol_wt", "logp", "hbd", "hba", "tpsa", "lipinski_violations"]
    pd.DataFrame(picked)[cols].round(3).to_csv(os.path.join(args.out_dir, "generated_molecules_grid.csv"), index=False)
    with open(os.path.join(args.out_dir, "generated_molecules_grid_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print("saved to", args.out_dir)


if __name__ == "__main__":
    main()
