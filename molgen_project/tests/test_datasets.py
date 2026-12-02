"""Tests for the real-dataset tooling: tolerant column names, filters, bad lines, homology-aware
clusters, per-protein cap, and the ChEMBL SQLite extractor (on a synthetic database)."""
import os
import sqlite3
import sys
import tempfile
import unittest

import pandas as pd

from molgen.merge import (
    cap_per_protein,
    load_clusters,
    load_source,
    merge_and_split,
    split_by_protein,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import make_protein_clusters as mpc  # noqa: E402
import prepare_chembl as pc  # noqa: E402

SEQ_A = "MKTAYIAKQRQISFVKSHFSRQ" * 3
SEQ_A2 = SEQ_A[:-1] + "W"                      # point mutant of A
SEQ_B = "GSHMLEDPVDAFKLEEQQDLRK" * 3
SEQ_C = "MVLSPADKTNVKAAWGKVGAHA" * 3
LIG = ["CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O", "CCCl"]


class TestColumnsAndFilters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "bdb.tsv")
        rows = [
            ("Homo sapiens", SEQ_A, "CCO", "5"), ("Mus musculus", SEQ_B, "CCN", "7"),
            ("Homo sapiens", SEQ_C, "CCC", ">10000"),
        ]
        with open(self.path, "w") as fh:
            fh.write("Organism\tChain Seq\tSMILES\tKi\n")
            for r in rows:
                fh.write("\t".join(r) + "\n")
            fh.write("only\ttwo\n")  # malformed row (too few fields) must be skipped
            fh.write("Homo sapiens\t" + SEQ_B + "\tCC(=O)O\t9\tEXTRA\n")  # too many fields

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, **kw):
        s = {"name": "bdb", "kind": "pairs", "path": self.path, "sep": "\t",
             "protein_col": ["Target Chain Sequence", "Chain Seq"], "smiles_col": ["Ligand SMILES", "SMILES"]}
        s.update(kw)
        return s

    def test_candidate_columns_and_bad_lines(self):
        df, rep = load_source(self.spec())
        # 3 good rows + the row with a stray extra field (kept, correctly aligned); the short row
        # has no SMILES and is dropped, so a malformed line never crashes or shifts columns
        self.assertEqual(len(df), 4)
        self.assertNotIn("two", set(df["sequence"]))

    def test_missing_column_message_lists_header(self):
        with self.assertRaises(ValueError) as cm:
            load_source(self.spec(protein_col=["nope1", "nope2"]))
        self.assertIn("Chain Seq", str(cm.exception))

    def test_filter_contains(self):
        df, _ = load_source(self.spec(filter_col="Organism", filter_contains="homo sapiens"))
        self.assertEqual(set(df["sequence"]), {SEQ_A, SEQ_B, SEQ_C})
        self.assertEqual(len(df), 3)  # the mouse row is gone

    def test_filter_requires_value(self):
        with self.assertRaises(ValueError):
            load_source(self.spec(filter_col="Organism"))

    def test_score_with_candidates_censored_dropped(self):
        df, _ = load_source(self.spec(score_col=["Ki (nM)", "Ki"], transform="nM_to_p", min_score=6.0))
        # Ki 5 nM -> pKi 8.3 and 7 nM -> 8.2 pass; ">10000" is censored and is dropped
        self.assertEqual(set(df["sequence"]), {SEQ_A, SEQ_B})


class TestClustersAndCap(unittest.TestCase):
    def frame(self):
        rows = []
        for seq, name in [(SEQ_A, "kinaseA"), (SEQ_A2, "other_name"), (SEQ_B, "protB"), (SEQ_C, "protC")]:
            for i, smi in enumerate(LIG):
                rows.append({"sequence": seq, "smiles": smi + ("" if i % 2 else ""), "protein_name": name})
        return pd.DataFrame(rows)

    def test_cluster_keeps_mutants_together(self):
        df = self.frame()
        clusters = {SEQ_A: "c0", SEQ_A2: "c0", SEQ_B: "c1", SEQ_C: "c2"}
        for seed in range(15):
            tr, te = split_by_protein(df, 0.34, seed, group_by_name=True, clusters=clusters)
            self.assertFalse(set(tr["sequence"]) & set(te["sequence"]))
            in_test = {SEQ_A, SEQ_A2} & set(te["sequence"])
            self.assertIn(len(in_test), (0, 2))  # both or neither

    def test_without_clusters_mutant_can_leak(self):
        df = self.frame()
        leaked = False
        for seed in range(40):
            tr, te = split_by_protein(df, 0.34, seed, group_by_name=True)
            if (SEQ_A in set(te["sequence"])) != (SEQ_A2 in set(te["sequence"])):
                leaked = True
        self.assertTrue(leaked, "different names + different sequences are not grouped without clusters")

    def test_load_clusters_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.csv")
            pd.DataFrame({"sequence": [SEQ_A.lower(), SEQ_B], "cluster": ["x", "y"]}).to_csv(p, index=False)
            self.assertEqual(load_clusters(p), {SEQ_A: "x", SEQ_B: "y"})
            pd.DataFrame({"seq": [SEQ_A]}).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_clusters(p)

    def test_cap_per_protein(self):
        df = self.frame()
        out = cap_per_protein(df, 3, seed=0)
        self.assertTrue((out.groupby("sequence").size() == 3).all())
        self.assertEqual(len(cap_per_protein(df, 0)), len(df))
        again = cap_per_protein(df, 3, seed=0)
        self.assertTrue(out.equals(again))  # deterministic

    def test_merge_and_split_with_cluster_and_cap(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "pairs.csv")
            self.frame().to_csv(src, index=False)
            cl = os.path.join(d, "cl.csv")
            pd.DataFrame({"sequence": [SEQ_A, SEQ_A2, SEQ_B, SEQ_C], "cluster": ["a", "a", "b", "c"]}).to_csv(cl, index=False)
            specs = [{"name": "p", "kind": "pairs", "path": src, "protein_col": "sequence",
                      "smiles_col": "smiles", "name_col": "protein_name"}]
            rep = merge_and_split(specs, os.path.join(d, "out"), test_frac=0.34, seed=1, group_by_name=True,
                                  cluster_file=cl, max_per_protein=2)
            tr = pd.read_csv(os.path.join(d, "out", "pairs_train.csv"))
            self.assertTrue((tr.groupby("sequence").size() <= 2).all())
            self.assertEqual(rep["max_per_protein"], 2)
            self.assertIn("train_pairs_removed_by_cap", rep)


class TestKmerClusters(unittest.TestCase):
    def test_kmer_groups_mutant_not_unrelated(self):
        out = mpc.cluster_kmer([SEQ_A, SEQ_A2, SEQ_B, SEQ_C], 0.8)
        self.assertEqual(out[SEQ_A], out[SEQ_A2])
        self.assertNotEqual(out[SEQ_A], out[SEQ_B])

    def test_parse_mmseqs_tsv(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r_cluster.tsv")
            with open(p, "w") as fh:
                fh.write("p0\tp0\np0\tp1\np2\tp2\n")
            out = mpc.parse_mmseqs_clusters(p, {"p0": "AAA", "p1": "AAB", "p2": "CCC"})
            self.assertEqual(out, {"AAA": "p0", "AAB": "p0", "CCC": "p2"})


class TestChemblExtractor(unittest.TestCase):
    def build(self, path, drop_col=False):
        con = sqlite3.connect(path)
        c = con.cursor()
        c.executescript("""
        CREATE TABLE activities(activity_id INTEGER, assay_id INT, molregno INT, standard_relation TEXT, pchembl_value REAL);
        CREATE TABLE assays(assay_id INT, tid INT, assay_type TEXT, confidence_score INT);
        CREATE TABLE target_dictionary(tid INT, target_type TEXT, pref_name TEXT, organism TEXT);
        CREATE TABLE target_components(tid INT, component_id INT);
        CREATE TABLE component_sequences(component_id INT, sequence TEXT);
        CREATE TABLE compound_structures(molregno INT, canonical_smiles TEXT);
        """)
        c.executemany("INSERT INTO target_dictionary VALUES (?,?,?,?)", [
            (1, "SINGLE PROTEIN", "Kinase A", "Homo sapiens"),
            (2, "PROTEIN COMPLEX", "Complex", "Homo sapiens"),
            (3, "SINGLE PROTEIN", "Mouse B", "Mus musculus")])
        c.executemany("INSERT INTO target_components VALUES (?,?)", [(1, 10), (2, 20), (3, 30)])
        c.executemany("INSERT INTO component_sequences VALUES (?,?)", [(10, SEQ_A), (20, SEQ_B), (30, SEQ_C)])
        c.executemany("INSERT INTO assays VALUES (?,?,?,?)", [(1, 1, "B", 9), (2, 2, "B", 9), (3, 3, "B", 9), (4, 1, "F", 9), (5, 1, "B", 4)])
        c.executemany("INSERT INTO compound_structures VALUES (?,?)", [(1, "CCO"), (2, "CCN"), (3, "CCC"), (4, "c1ccccc1")])
        c.executemany("INSERT INTO activities VALUES (?,?,?,?,?)", [
            (1, 1, 1, "=", 7.0), (2, 1, 1, "=", 9.0),      # same pair twice -> averaged to 8.0
            (3, 1, 2, "=", 5.0),                             # below pChEMBL 6 -> dropped
            (4, 1, 3, ">", 8.0),                             # censored -> dropped
            (5, 2, 1, "=", 8.0),                             # protein complex -> dropped
            (6, 3, 4, "=", 8.0),                             # mouse target (kept unless organism filter)
            (7, 4, 1, "=", 8.0),                             # functional assay -> dropped
            (8, 5, 2, "=", 8.0)])                            # low confidence -> dropped
        con.commit()
        con.close()

    def test_extract_filters_and_averages(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "c.db")
            self.build(db)
            df = pc.extract(db)
            self.assertEqual(len(df), 2)
            row = df[df["smiles"] == "CCO"].iloc[0]
            self.assertEqual(row["sequence"], SEQ_A)
            self.assertAlmostEqual(row["pchembl_value"], 8.0)
            human = pc.extract(db, organism="homo sapiens")
            self.assertEqual(set(human["sequence"]), {SEQ_A})

    def test_schema_error_is_clear(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "bad.db")
            sqlite3.connect(db).execute("CREATE TABLE activities(x INT)").connection.commit()
            with self.assertRaises(SystemExit):
                pc.extract(db)


if __name__ == "__main__":
    unittest.main()
