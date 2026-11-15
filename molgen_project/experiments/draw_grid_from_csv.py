"""Draw a labelled molecule grid from the CSV written by `python -m molgen.generate`.

    python experiments/draw_grid_from_csv.py lck_candidates.csv --out lck_grid.png

Keeps rows that are drug-like and ring-sane (and novel, when the novel column is filled in), then
shows up to --n by descending QED, skipping any molecule with Tanimoto >= 0.5 to one already shown.
Like the stored grid, this is a selection, not a random sample. Needs only pandas and RDKit.
"""
import argparse

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="candidates_grid.png")
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    total = len(df)
    df = df[df["drug_like"].astype(str).str.lower() == "true"]
    if "ring_sane" in df.columns:
        df = df[df["ring_sane"].astype(str).str.lower() == "true"]
    if "novel" in df.columns and df["novel"].notna().any():
        df = df[df["novel"].astype(str).str.lower() == "true"]
    df = df.sort_values("qed", ascending=False)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols, legends, fps = [], [], []
    for _, r in df.iterrows():
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        fp = gen.GetFingerprint(m)
        if all(DataStructs.TanimotoSimilarity(fp, f) < 0.5 for f in fps):
            fps.append(fp)
            mols.append(m)
            legends.append(f"{len(mols)}.  QED {r['qed']:.2f}  |  SA {r['sa_score']:.1f}")
        if len(mols) == args.n:
            break
    print(f"{total} valid unique molecules in CSV -> {len(df)} pass the filters -> {len(mols)} shown")
    if not mols:
        raise SystemExit("nothing passed the filters; generate more molecules (--n 200)")
    opts = Draw.MolDrawOptions()
    opts.legendFontSize = 22
    opts.bondLineWidth = 2
    opts.padding = 0.08
    img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(480, 360), legends=legends, drawOptions=opts)
    img.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
