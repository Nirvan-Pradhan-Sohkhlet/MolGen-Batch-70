"""Look for generated molecules that closely resemble KNOWN binders of the protein they were made for.

For every protein in a held-out test set (pairs_test.csv or pairs_test_bindingdb.csv) the model samples
molecules; each novel, valid molecule is compared (Morgan radius-2 Tanimoto) with that protein's known
binders. A molecule at or above --threshold (default 0.5) is an "analog hit". The same count is made for
two controls that cannot know this protein: molecules generated for ANOTHER test protein and molecules
generated with NO protein, both compared with this protein's binders. If the real hit rate is clearly above
the controls, the model proposes analogs of known binders more often than chance.

    python experiments/find_analogs.py --run-dir runs/final --test-csv data/bindingdb_external_v2/pairs_test_bindingdb.csv \\
        --esm-model $HOME/models/esm2_150M --esm-cache data/esm2_150M_bdb_v2_cache.pt --out-dir experiments/results/analogs

Use a COPY of the cache if proteins are missing from it. Resemblance to a known binder is NOT proof of
binding: it is the usual first filter before docking or a lab assay. Training molecules are excluded
(novel only); the test ligands were removed from training by the leakage controls.

Outputs: analog_hits.csv (every hit with its closest known binder), analog_summary.json, analog_per_protein.csv
and analog_hits_grid.png (best hits next to the known binder they resemble).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molgen.chem import evaluate_smiles  # noqa: E402
from molgen.generate import load_checkpoint, sample_smiles  # noqa: E402

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def read_set(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def fingerprints(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.append((s, GEN.GetFingerprint(m)))
    return out


def best_match(gen_fps, bind_fps):
    """For each generated (smiles, fp): (max Tanimoto, index of the closest known binder)."""
    bfp = [f for _, f in bind_fps]
    res = []
    for _, fp in gen_fps:
        sims = DataStructs.BulkTanimotoSimilarity(fp, bfp)
        j = int(np.argmax(sims))
        res.append((float(sims[j]), j))
    return res


def novel_valid_unique(raw, ref):
    seen, out = set(), []
    for s in raw:
        e = evaluate_smiles(s)
        if e is not None and e["smiles"] not in seen:
            seen.add(e["smiles"])
            if e["smiles"] not in ref:
                out.append(e["smiles"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--test-csv", required=True, help="columns: sequence, smiles[, protein_name]")
    ap.add_argument("--esm-model", default=None)
    ap.add_argument("--esm-cache", default=None, help="embedding cache holding the test proteins (use a copy)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="experiments/results/analogs")
    ap.add_argument("--n-proteins", type=int, default=50)
    ap.add_argument("--min-binders", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=500, help="samples per protein")
    ap.add_argument("--threshold", type=float, default=0.5, help="Tanimoto that counts as an analog hit")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, pv, sv = load_checkpoint(os.path.join(a.run_dir, "best.pt"), device)
    ref = read_set(os.path.join(a.run_dir, "train_smiles.txt")) | \
        read_set(os.path.join(a.run_dir, "pretrain", "train_smiles.txt"))

    df = pd.read_csv(a.test_csv, dtype=str).dropna(subset=["sequence", "smiles"])
    if "protein_name" not in df.columns:
        df["protein_name"] = ""
    df["protein_name"] = df["protein_name"].fillna("")
    prots, used = [], {}
    for seq, g in df.groupby("sequence"):
        binders = list(g["smiles"].drop_duplicates())
        if len(binders) < a.min_binders:
            continue
        base = g["protein_name"].iloc[0] or f"protein_{len(prots)}"
        used[base] = used.get(base, 0) + 1
        prots.append((base if used[base] == 1 else f"{base}_{used[base]}", seq, binders))
    prots = sorted(prots, key=lambda p: (-len(p[2]), p[0]))[: a.n_proteins]
    if len(prots) < 2:
        raise SystemExit("need at least 2 test proteins with enough known binders")
    print(f"{len(prots)} proteins; sampling {a.n_samples} molecules for each, plus {a.n_samples} with no protein")

    def gen(protein):
        return novel_valid_unique(sample_smiles(
            model, pv, sv, protein, a.n_samples, temperature=a.temperature, top_k=a.top_k, batch_size=100,
            seed=a.seed, esm_model=a.esm_model, esm_cache_path=a.esm_cache), ref)

    own = {}
    for i, (name, seq, _) in enumerate(prots):
        own[name] = fingerprints(gen(seq))
        print(f"  {i + 1}/{len(prots)} {name[:40]}: {len(own[name])} novel valid unique", flush=True)
    empty = fingerprints(gen(""))

    rows, hits = [], []
    for i, (name, seq, binders) in enumerate(prots):
        bind_fps = fingerprints(binders)
        wrong_name = prots[(i + 1) % len(prots)][0]       # molecules made for a different protein
        res = {}
        for label, fps in (("own", own[name]), ("wrong", own[wrong_name]), ("empty", empty)):
            res[label] = best_match(fps, bind_fps) if fps else []
        rate = lambda r: (sum(s >= a.threshold for s, _ in r) / len(r)) if r else 0.0
        rows.append({"protein": name, "n_known_binders": len(bind_fps), "n_generated": len(own[name]),
                     "hit_rate_own": rate(res["own"]), "hit_rate_wrong": rate(res["wrong"]),
                     "hit_rate_empty": rate(res["empty"]),
                     "hits_own": sum(s >= a.threshold for s, _ in res["own"]),
                     "best_tanimoto_own": max((s for s, _ in res["own"]), default=0.0),
                     "best_tanimoto_wrong": max((s for s, _ in res["wrong"]), default=0.0),
                     "best_tanimoto_empty": max((s for s, _ in res["empty"]), default=0.0)})
        for (smi, _), (sim, j) in zip(own[name], res["own"]):
            if sim >= a.threshold:
                hits.append({"protein": name, "generated_smiles": smi, "tanimoto": round(sim, 3),
                             "closest_known_binder": bind_fps[j][0]})

    pp = pd.DataFrame(rows)
    pp.round(4).to_csv(os.path.join(a.out_dir, "analog_per_protein.csv"), index=False)
    hdf = pd.DataFrame(hits, columns=["protein", "generated_smiles", "tanimoto", "closest_known_binder"])
    hdf = hdf.sort_values("tanimoto", ascending=False)
    hdf.to_csv(os.path.join(a.out_dir, "analog_hits.csv"), index=False)

    summary = {"threshold": a.threshold, "n_proteins": len(prots), "n_samples_per_protein": a.n_samples,
               "mean_hit_rate_own": float(pp["hit_rate_own"].mean()),
               "mean_hit_rate_wrong_protein": float(pp["hit_rate_wrong"].mean()),
               "mean_hit_rate_no_protein": float(pp["hit_rate_empty"].mean()),
               "total_hits_own": int(pp["hits_own"].sum()),
               "proteins_with_a_hit": int((pp["hits_own"] > 0).sum()),
               "proteins_own_best_beats_both_controls": int(((pp["best_tanimoto_own"] > pp["best_tanimoto_wrong"]) &
                                                             (pp["best_tanimoto_own"] > pp["best_tanimoto_empty"])).sum()),
               "mean_best_tanimoto_own": float(pp["best_tanimoto_own"].mean()),
               "mean_best_tanimoto_wrong": float(pp["best_tanimoto_wrong"].mean()),
               "mean_best_tanimoto_empty": float(pp["best_tanimoto_empty"].mean())}
    with open(os.path.join(a.out_dir, "analog_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))

    # grid: best hit per protein (up to 8), generated molecule next to the known binder it resembles
    best = hdf.drop_duplicates("protein").head(8) if len(hdf) else hdf
    if len(best):
        mols, legends = [], []
        for _, r in best.iterrows():
            mols += [Chem.MolFromSmiles(r["generated_smiles"]), Chem.MolFromSmiles(r["closest_known_binder"])]
            legends += [f"GENERATED for {r['protein'][:18]} (Tc {r['tanimoto']:.2f})", "closest KNOWN binder"]
        opts = Draw.MolDrawOptions()
        opts.legendFontSize = 20
        opts.bondLineWidth = 2
        Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(420, 330), legends=legends,
                             drawOptions=opts).save(os.path.join(a.out_dir, "analog_hits_grid.png"))
    else:
        print("no analog hit at this threshold; try --threshold 0.4 or more --n-samples")
    print("saved to", a.out_dir)


if __name__ == "__main__":
    main()
