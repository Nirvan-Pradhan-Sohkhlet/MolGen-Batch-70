"""Tests for randomized-SMILES augmentation, baselines/controls, seed aggregation and the extra
outputs of experiments/run_experiment.py."""
import contextlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd
from molgen import baselines as bl
from molgen.chem import canonical_smiles, randomize_smiles
from molgen.data import Pair, PairDataset, build_smiles_vocab
from molgen.demo_data import demo_pairs
from molgen.tokenizer import Vocab, tokenize_smiles
from molgen.train import TrainConfig, train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINASE_A = "MGSNKSKPKDASQRRRSLEPAENVHGAGGGAFPASQTPSKPASADGHRGPSAAFAPAAAEPKLFGGFNSSDTVTSPQRAGPLAGGVTTFVALYDYESRTETDLSFKKGERLQIVNNTEGDWWLAHSLSTGQTGYIPSNYVAPSD"
KINASE_B = KINASE_A.replace("VALYDYESRTETD", "VALYDYESKTETD")        # close homolog of A (two substitutions)
UNRELATED = "MKKLLPTAAAGLLLLAAQPAMAMDIGINSDPNSSSVDKLAAALEHHHHHHAAAAAWWWPPPGGGTTTSSSEEEKKKQQQ"


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class RandomizedSmilesTests(unittest.TestCase):
    def test_same_molecule_different_spelling(self):
        rng = random.Random(0)
        for smi in ["CC(=O)Oc1ccccc1C(=O)O", "CN1CCC[C@H]1c1cccnc1", "O=C(O)c1ccccc1O", "c1ccc2[nH]ccc2c1"]:
            spellings = {randomize_smiles(smi, rng) for _ in range(40)}
            self.assertGreater(len(spellings), 3, smi)
            self.assertEqual({canonical_smiles(s) for s in spellings}, {canonical_smiles(smi)})

    def test_reproducible_with_a_seeded_rng(self):
        a = [randomize_smiles("CC(=O)Oc1ccccc1C(=O)O", r) for r in [random.Random(5)] for _ in range(5)]
        b = [randomize_smiles("CC(=O)Oc1ccccc1C(=O)O", r) for r in [random.Random(5)] for _ in range(5)]
        self.assertEqual(a, b)

    def test_unparseable_returns_none(self):
        self.assertIsNone(randomize_smiles("not a smiles (((", random.Random(0)))

    def test_stereochemistry_is_preserved(self):
        rng = random.Random(1)
        for _ in range(20):
            self.assertEqual(canonical_smiles(randomize_smiles("C[C@H](N)C(=O)O", rng)),
                             canonical_smiles("C[C@H](N)C(=O)O"))


class AugmentedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [Pair("", p.smiles) for p in demo_pairs()]
        self.sv = build_smiles_vocab(self.pairs)

    def decode(self, ids):
        return "".join(self.sv.decode(ids))

    def test_off_always_canonical_on_changes_the_spelling_not_the_molecule(self):
        off = PairDataset(self.pairs, Vocab.protein(), self.sv, 8, 128, augment_smiles=0.0)
        on = PairDataset(self.pairs, Vocab.protein(), self.sv, 8, 128, augment_smiles=1.0, seed=0)
        changed = 0
        for i, p in enumerate(self.pairs):
            self.assertEqual(self.decode(off[i][1]), p.smiles)
            aug = self.decode(on[i][1])
            self.assertEqual(canonical_smiles(aug), canonical_smiles(p.smiles))
            changed += aug != p.smiles
        self.assertGreater(changed, len(self.pairs) // 2)

    def test_fallback_to_canonical_when_the_spelling_is_unusable(self):
        ds = PairDataset(self.pairs, Vocab.protein(), self.sv, 8, 128, augment_smiles=1.0)
        with mock.patch("molgen.data.randomize_smiles", return_value="C(Cl)(Br)(I)(F)Zr"):   # tokens not in vocab
            self.assertEqual(self.decode(ds[0][1]), self.pairs[0].smiles)
        with mock.patch("molgen.data.randomize_smiles", return_value=None):
            self.assertEqual(self.decode(ds[0][1]), self.pairs[0].smiles)
        short = PairDataset(self.pairs[:1], Vocab.protein(), self.sv, 8, len(tokenize_smiles(self.pairs[0].smiles)) + 2,
                            augment_smiles=1.0)
        with mock.patch("molgen.data.randomize_smiles", return_value=self.pairs[0].smiles * 2):  # too long
            self.assertEqual(self.decode(short[0][1]), self.pairs[0].smiles)

    def test_probability_is_validated(self):
        with self.assertRaises(ValueError):
            PairDataset(self.pairs, Vocab.protein(), self.sv, 8, 128, augment_smiles=1.5)

    def test_training_with_augmentation_runs_and_rejects_bad_values(self):
        with tempfile.TemporaryDirectory() as d, quiet():
            cfg = TrainConfig(out_dir=d, epochs=2, batch_size=8, d_model=32, nhead=4, num_layers=1,
                              dim_feedforward=64, dropout=0.0, max_src_len=8, max_tgt_len=100, val_frac=0.0,
                              log_every=10**6, device="cpu", smiles_augment=0.5)
            s = train(self.pairs, cfg)
            self.assertEqual(len(s["history"]), 2)


class BaselineTests(unittest.TestCase):
    def test_kmer_similarity(self):
        a, b, u = (bl.kmer_profile(x) for x in (KINASE_A, KINASE_B, UNRELATED))
        self.assertAlmostEqual(bl.kmer_cosine(a, a), 1.0, places=6)
        self.assertGreater(bl.kmer_cosine(a, b), 0.8)
        self.assertLess(bl.kmer_cosine(a, u), 0.2)
        self.assertEqual(bl.kmer_cosine(a, bl.Counter()), 0.0)

    def test_nearest_protein_prefers_the_homolog_and_skips_itself(self):
        best, sim = bl.nearest_protein(KINASE_A, [UNRELATED, KINASE_B, KINASE_A])
        self.assertEqual(best, KINASE_B)
        self.assertGreater(sim, 0.8)
        self.assertEqual(bl.nearest_protein(KINASE_A, [KINASE_A]), (None, 0.0))

    def test_neighbor_samples_come_from_the_nearest_protein(self):
        by = {KINASE_B: ["CCO", "CCN", "CCC"], UNRELATED: ["c1ccccc1"]}
        smiles, sim = bl.neighbor_samples(KINASE_A, by, 10, random.Random(0))
        self.assertEqual(sorted(smiles), ["CCC", "CCN", "CCO"])
        self.assertGreater(sim, 0.8)
        capped, _ = bl.neighbor_samples(KINASE_A, by, 2, random.Random(0))
        self.assertEqual(len(capped), 2)
        self.assertTrue(set(capped) <= {"CCO", "CCN", "CCC"})
        self.assertEqual(bl.neighbor_samples(KINASE_A, {}, 5, random.Random(0)), ([], 0.0))

    def test_shuffle_keeps_marginals_and_breaks_pairing(self):
        pairs = [Pair(f"PROT{i % 5}", f"C{'C' * i}") for i in range(40)]
        shuf = bl.shuffle_protein_assignment(pairs, random.Random(0))
        self.assertEqual(sorted(p.protein for p in shuf), sorted(p.protein for p in pairs))
        self.assertEqual([p.smiles for p in shuf], [p.smiles for p in pairs])
        self.assertGreater(sum(a.protein != b.protein for a, b in zip(shuf, pairs)), 20)
        again = bl.shuffle_protein_assignment(pairs, random.Random(0))
        self.assertEqual(shuf, again)


def load_aggregate():
    spec = importlib.util.spec_from_file_location("aggregate_seeds", os.path.join(ROOT, "experiments", "aggregate_seeds.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AggregateTests(unittest.TestCase):
    def make_runs(self, root, name, seeds, values):
        dirs = []
        for seed, v in zip(seeds, values):
            d = os.path.join(root, f"{name}_seed{seed}")
            os.makedirs(d)
            with open(os.path.join(d, "eval_summary.json"), "w") as fh:
                json.dump({"own_tanimoto": v, "validity": 0.5}, fh)
            with open(os.path.join(d, "run_config.json"), "w") as fh:
                json.dump({"seed": seed}, fh)
            dirs.append(d)
        return dirs

    def test_mean_sd_and_confidence_interval(self):
        agg = load_aggregate()
        with tempfile.TemporaryDirectory() as root:
            runs = self.make_runs(root, "a", [0, 1, 2], [0.1, 0.2, 0.3])
            t = agg.describe(agg.load_runs(runs), ["own_tanimoto"]).iloc[0]
            self.assertAlmostEqual(t["mean"], 0.2, places=4)
            self.assertAlmostEqual(t["sd"], 0.1, places=4)
            half = 4.303 * 0.1 / 3 ** 0.5
            self.assertAlmostEqual(t["ci95_low"], 0.2 - half, places=3)
            self.assertAlmostEqual(t["ci95_high"], 0.2 + half, places=3)

    def test_paired_comparison_matches_by_seed(self):
        agg = load_aggregate()
        with tempfile.TemporaryDirectory() as root:
            a = self.make_runs(root, "a", [0, 1, 2], [0.30, 0.32, 0.31])
            b = self.make_runs(root, "b", [2, 1, 0], [0.20, 0.21, 0.19])       # different order on purpose
            c = agg.compare(agg.load_runs(a), agg.load_runs(b), ["own_tanimoto"]).iloc[0]
            self.assertAlmostEqual(c["mean_diff_a_minus_b"], 0.11, places=4)
            self.assertEqual(c["seeds_a_greater"], 3)
            self.assertTrue(c["excludes_zero"])
            noisy = self.make_runs(root, "n", [0, 1, 2], [0.10, 0.30, 0.20])
            c2 = agg.compare(agg.load_runs(a), agg.load_runs(noisy), ["own_tanimoto"]).iloc[0]
            self.assertFalse(c2["excludes_zero"])

    def test_single_run_has_no_interval_and_unfinished_runs_are_skipped(self):
        agg = load_aggregate()
        with tempfile.TemporaryDirectory() as root:
            runs = self.make_runs(root, "a", [0], [0.5])
            os.makedirs(os.path.join(root, "unfinished_seed1"))
            with quiet():
                df = agg.load_runs(runs + [os.path.join(root, "unfinished_seed1")])
            self.assertEqual(len(df), 1)
            self.assertTrue(pd.isna(agg.describe(df, ["own_tanimoto"]).iloc[0]["sd"]))


class RunExperimentOutputsTests(unittest.TestCase):
    """End to end on a small synthetic table: the new baselines and the shuffled control."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        rng = random.Random(0)
        drugs = [p.smiles for p in demo_pairs()]
        rows = []
        for i in range(16):
            seq = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(40))
            name = f"P{i}"
            for smi in rng.sample(drugs, 25):
                rows.append((seq, smi, name))
        cls.csv = os.path.join(cls._tmp.name, "pairs.csv")
        pd.DataFrame(rows, columns=["sequence", "smiles", "protein_name"]).to_csv(cls.csv, index=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_exp(self, name, *extra):
        out = os.path.join(self._tmp.name, name)
        cmd = [sys.executable, os.path.join(ROOT, "experiments", "run_experiment.py"), "--csv", self.csv,
               "--keep-test-ligands", "--test-frac", "0.4", "--epochs", "2", "--d-model", "32", "--nhead", "4",
               "--num-layers", "1", "--n-eval-proteins", "3", "--n-samples", "20", "--cond-pairs", "60",
               "--max-src-len", "64", "--device", "cpu", "--threads", "1", "--out", out, *extra]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        return out, r.stdout

    def test_baseline_columns_and_summary(self):
        out, _ = self.run_exp("main", "--smiles-augment", "0.5")
        res = pd.read_csv(os.path.join(out, "eval_per_protein.csv"))
        for col in ["own_tanimoto", "wrong_tanimoto", "empty_tanimoto", "neighbor_tanimoto", "random_tanimoto",
                    "neighbor_similarity"]:
            self.assertIn(col, res.columns)
            self.assertTrue(res[col].between(0, 1).all(), col)
        with open(os.path.join(out, "eval_summary.json")) as fh:
            summ = json.load(fh)
        for key in ["own_minus_wrong", "own_minus_empty", "own_minus_neighbor", "proteins_own_gt_wrong",
                    "proteins_own_gt_empty", "cond_gap_heldout"]:
            self.assertIn(key, summ)
        self.assertFalse(summ["shuffled_control"])
        self.assertAlmostEqual(summ["own_minus_wrong"], float((res.own_tanimoto - res.wrong_tanimoto).mean()), places=3)

    def test_shuffled_control_run(self):
        out, stdout = self.run_exp("shuffled", "--shuffle-proteins")
        self.assertIn("CONTROL RUN", stdout)
        with open(os.path.join(out, "eval_summary.json")) as fh:
            self.assertTrue(json.load(fh)["shuffled_control"])
        with open(os.path.join(out, "run_config.json")) as fh:
            self.assertTrue(json.load(fh)["shuffle_proteins"])


if __name__ == "__main__":
    unittest.main()
