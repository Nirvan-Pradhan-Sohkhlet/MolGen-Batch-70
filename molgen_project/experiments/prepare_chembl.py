"""Turn a ChEMBL SQLite dump into a protein-ligand pairs CSV that `molgen.merge` can read.

Get the dump on the LOGIN node (compute nodes are offline):
  https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/  ->  chembl_XX_sqlite.tar.gz (~5 GB)
  tar xzf chembl_XX_sqlite.tar.gz   # gives chembl_XX/chembl_XX.db

Run:
  python experiments/prepare_chembl.py --db chembl_XX/chembl_XX.db --out data/chembl_pairs.csv

Keeps one row per (protein sequence, ligand SMILES) measured in a binding assay against a single
protein target, with an exact (=) pChEMBL value (pChEMBL = -log10 of a molar IC50/Ki/Kd/EC50...).
Defaults: assay_type 'B' (binding), confidence_score >= 8 (direct single-protein target),
pChEMBL >= 6 (about 1 uM or better), organism filter off. Ligands with several measurements for the
same protein are averaged.

Then reference it in the merge config as
  {"name": "chembl", "kind": "pairs", "path": "data/chembl_pairs.csv",
   "protein_col": "sequence", "smiles_col": "smiles", "name_col": "protein_name"}
(the score is already thresholded here, so no score_col is needed).
"""
from __future__ import annotations

import argparse
import sqlite3
import sys

import pandas as pd

REQUIRED = {
    "activities": ["assay_id", "molregno", "standard_relation", "pchembl_value"],
    "assays": ["assay_id", "tid", "assay_type", "confidence_score"],
    "target_dictionary": ["tid", "target_type", "pref_name", "organism"],
    "target_components": ["tid", "component_id"],
    "component_sequences": ["component_id", "sequence"],
    "compound_structures": ["molregno", "canonical_smiles"],
}


def check_schema(con: sqlite3.Connection) -> None:
    for table, cols in REQUIRED.items():
        found = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
        if not found:
            sys.exit(f"table '{table}' not found: is this a ChEMBL SQLite file (chembl_XX.db)?")
        missing = [c for c in cols if c not in found]
        if missing:
            sys.exit(f"table '{table}' lacks columns {missing}; the ChEMBL schema may have changed "
                     f"(columns found: {found})")


QUERY = """
SELECT cs.sequence AS sequence,
       cmp.canonical_smiles AS smiles,
       td.pref_name AS protein_name,
       AVG(act.pchembl_value) AS pchembl_value
FROM activities act
JOIN assays a ON a.assay_id = act.assay_id
JOIN target_dictionary td ON td.tid = a.tid
JOIN target_components tc ON tc.tid = td.tid
JOIN component_sequences cs ON cs.component_id = tc.component_id
JOIN compound_structures cmp ON cmp.molregno = act.molregno
WHERE td.target_type = 'SINGLE PROTEIN'
  AND a.assay_type = ?
  AND a.confidence_score >= ?
  AND act.standard_relation = '='
  AND act.pchembl_value IS NOT NULL
  AND act.pchembl_value >= ?
  AND cs.sequence IS NOT NULL
  AND cmp.canonical_smiles IS NOT NULL
  {organism}
GROUP BY cs.sequence, cmp.canonical_smiles
"""


def extract(db: str, assay_type: str = "B", min_confidence: int = 8, min_pchembl: float = 6.0,
            organism: str = "", limit: int = 0) -> pd.DataFrame:
    con = sqlite3.connect(db)
    try:
        check_schema(con)
        params = [assay_type, min_confidence, min_pchembl]
        org_sql = ""
        if organism:
            org_sql = "AND LOWER(td.organism) LIKE ?"
            params.append(f"%{organism.lower()}%")
        sql = QUERY.format(organism=org_sql) + (f" LIMIT {int(limit)}" if limit else "")
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="chembl_pairs.csv")
    ap.add_argument("--assay-type", default="B", help="B = binding, F = functional")
    ap.add_argument("--min-confidence", type=int, default=8)
    ap.add_argument("--min-pchembl", type=float, default=6.0)
    ap.add_argument("--organism", default="", help='e.g. "Homo sapiens" (default: all organisms)')
    ap.add_argument("--limit", type=int, default=0, help="debug: stop after N rows")
    a = ap.parse_args()
    df = extract(a.db, a.assay_type, a.min_confidence, a.min_pchembl, a.organism, a.limit)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} pairs, {df['sequence'].nunique()} proteins, "
          f"{df['smiles'].nunique()} ligands")


if __name__ == "__main__":
    main()
