"""Convert the DAVIS / KIBA kinase datasets (DeepDTA / GraphDTA format) into a
(sequence, smiles) table of *binders* for molgen.

Usage: python3 -I prepare_dta.py <data_dir_containing davis/ and kiba/> <out_dir>

The affinity matrices are pickles. Unpickling untrusted files can execute code, so a
restricted Unpickler is used that only allows the three numpy names the files reference
(verified beforehand with pickletools); anything else raises.
"""
import csv
import io
import json
import os
import pickle
import sys

import numpy as np

try:  # numpy >= 2
    from numpy._core.multiarray import _reconstruct
except ImportError:  # pragma: no cover
    from numpy.core.multiarray import _reconstruct

ALLOWED = {
    ("numpy", "dtype"): np.dtype,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"blocked global: {module}.{name}")


def load_matrix(path):
    with open(path, "rb") as fh:
        return SafeUnpickler(io.BytesIO(fh.read()), encoding="latin1").load()


# Binder thresholds commonly used with these benchmarks:
#   DAVIS: Kd in nM -> pKd = -log10(Kd / 1e9); binder if pKd >= 7  (Kd <= 100 nM)
#   KIBA : KIBA score; binder if score >= 12.1
def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    stats = {}
    for name in ("davis", "kiba"):
        base = os.path.join(data_dir, name)
        ligands = json.load(open(os.path.join(base, "ligands_can.txt")))
        proteins = json.load(open(os.path.join(base, "proteins.txt")))
        Y = np.asarray(load_matrix(os.path.join(base, "Y")), dtype=float)
        assert Y.shape == (len(ligands), len(proteins)), (Y.shape, len(ligands), len(proteins))
        if name == "davis":
            with np.errstate(divide="ignore"):
                score = -np.log10(Y / 1e9)
            thr = 7.0
        else:
            score, thr = Y, 12.1
        lig_smiles = list(ligands.values())
        prot_names = list(proteins.keys())
        prot_seqs = list(proteins.values())
        n_binders = 0
        for i, smi in enumerate(lig_smiles):
            for j, seq in enumerate(prot_seqs):
                v = score[i, j]
                if np.isfinite(v) and v >= thr:
                    rows.append((prot_names[j], seq, smi, name, round(float(v), 3)))
                    n_binders += 1
        stats[name] = dict(ligands=len(ligands), proteins=len(proteins),
                           measured=int(np.isfinite(score).sum()), binders=n_binders)
    out = os.path.join(out_dir, "kinase_binders.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["protein_name", "sequence", "smiles", "dataset", "score"])
        w.writerows(rows)
    print(json.dumps(stats, indent=2))
    print("total binder pairs:", len(rows), "->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
