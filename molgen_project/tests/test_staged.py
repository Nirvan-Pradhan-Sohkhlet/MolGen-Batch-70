"""Tests for the staged pipeline: shared vocabulary, pre-train -> fine-tune, mixing,
protein dropout, protein-level splits and the dataset merge tool."""
import contextlib
import io
import json
import os
import tempfile
import unittest

import pandas as pd
import torch

from molgen.data import (
    Pair,
    PairDataset,
    build_smiles_vocab,
    clean_pairs,
    filter_in_vocab,
    mix_pairs,
    split_pairs,
)
from molgen.demo_data import DEMO_SMILES, demo_pairs
from molgen.generate import load_checkpoint, sample_smiles
from molgen.merge import (
    base_protein_name,
    load_source,
    main as merge_main,
    merge_and_split,
    merge_sources,
    split_by_protein,
)
from molgen.tokenizer import BOS_ID, EOS_ID, Vocab
from molgen.train import TrainConfig, parse_args, train
from molgen.train import main as train_main


def write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def tiny_cfg(out, **kw):
    base = dict(out_dir=out, epochs=1, batch_size=8, lr=2e-3, d_model=64, nhead=4, num_layers=2,
                dim_feedforward=128, dropout=0.0, max_src_len=96, max_tgt_len=100,
                val_frac=0.0, log_every=10**6, device="cpu")
    base.update(kw)
    return TrainConfig(**base)


class VocabPersistenceTests(unittest.TestCase):
    def test_roundtrip(self):
        v = Vocab.from_tokens([["C", "O", "[nH]"]])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.json")
            v.save(p)
            w = Vocab.load(p)
        self.assertEqual(v.itos, w.itos)
        self.assertEqual(v.stoi, w.stoi)

    def test_load_rejects_file_without_special_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.json")
            write(p, json.dumps({"itos": ["a", "b"]}))
            with self.assertRaises(ValueError):
                Vocab.load(p)

    def test_covers(self):
        v = Vocab.from_tokens([["C", "O"]])
        self.assertTrue(v.covers(["C", "O", "C"]))
        self.assertFalse(v.covers(["C", "[Se]"]))


class DataStageTests(unittest.TestCase):
    def test_filter_in_vocab(self):
        v = Vocab.from_tokens([["C", "O"]])
        kept, dropped = filter_in_vocab([Pair("", "CCO"), Pair("", "CCN")], v)
        self.assertEqual([p.smiles for p in kept], ["CCO"])
        self.assertEqual(dropped, 1)

    def test_mix_pairs_caps_unconditional_share(self):
        cond = [Pair("ACD", "C" * (i + 1)) for i in range(10)]
        uncond = [Pair("", "C" * (i + 1)) for i in range(100)]
        out = mix_pairs(cond + uncond, 0.2, seed=3)
        self.assertEqual(sum(1 for p in out if p.protein), 10)       # all conditional kept
        self.assertEqual(sum(1 for p in out if not p.protein), 2)    # 0.2/0.8 * 10 = 2.5 -> 2
        self.assertEqual(out, mix_pairs(cond + uncond, 0.2, seed=3))  # deterministic
        self.assertEqual(len(mix_pairs(cond + uncond, None)), 110)    # None = unchanged
        self.assertEqual(len(mix_pairs(uncond, 0.1)), 100)            # pure pre-training kept
        self.assertEqual(len(mix_pairs(cond, 0.5)), 10)               # nothing to cap
        self.assertEqual(sum(1 for p in mix_pairs(cond + uncond, 0.0) if not p.protein), 0)
        with self.assertRaises(ValueError):
            mix_pairs(cond + uncond, 1.0)

    def test_protein_dropout(self):
        pairs = clean_pairs(demo_pairs())
        pv, sv = Vocab.protein(), build_smiles_vocab(pairs)
        null = [BOS_ID, EOS_ID]
        always = PairDataset(pairs, pv, sv, 96, 100, protein_dropout=1.0)
        never = PairDataset(pairs, pv, sv, 96, 100, protein_dropout=0.0)
        half = PairDataset(pairs, pv, sv, 96, 100, protein_dropout=0.5, seed=1)
        self.assertTrue(all(always[i][0] == null for i in range(len(always))))
        self.assertTrue(all(never[i][0] != null for i in range(len(never))))
        hits = sum(half[i % len(half)][0] == null for i in range(2000))
        self.assertTrue(0.44 < hits / 2000 < 0.56)
        # the SMILES target is never altered by dropout
        self.assertEqual(always[0][1], never[0][1])
        with self.assertRaises(ValueError):
            PairDataset(pairs, pv, sv, 96, 100, protein_dropout=1.5)

    def test_split_by_protein_keeps_proteins_apart(self):
        cond = [Pair(f"PROT{'A' * (i + 1)}", f"{'C' * (j + 1)}") for i in range(12) for j in range(5)]
        uncond = [Pair("", "C" * (k + 1) + "O") for k in range(20)]
        train_p, val_p = split_pairs(cond + uncond, 0.2, seed=0, by_protein=True)
        self.assertEqual(len(train_p) + len(val_p), 80)
        tr = {p.protein for p in train_p if p.protein}
        va = {p.protein for p in val_p if p.protein}
        self.assertTrue(tr and va)
        self.assertEqual(tr & va, set())
        self.assertTrue(any(not p.protein for p in val_p))      # unconditional split randomly

    def test_split_by_protein_single_protein_stays_in_train(self):
        pairs = [Pair("ONLYPROT", "C" * (i + 1)) for i in range(12)]
        train_p, val_p = split_pairs(pairs, 0.3, by_protein=True)
        self.assertEqual((len(train_p), len(val_p)), (12, 0))


def alkane_sources(d):
    """Six proteins, each binding one shared ligand (CCO) plus one unique alkane."""
    seqs = ["AAAAAA", "DDDDDD", "EEEEEE", "FFFFFF", "GGGGGG", "HHHHHH"]
    rows = ["seq,lig"]
    for i, s in enumerate(seqs):
        rows.append(f"{s},CCO")
        rows.append(f"{s},{'C' * (i + 3)}")
    path = os.path.join(d, "alk.csv")
    write(path, "\n".join(rows) + "\n")
    return [{"name": "alk", "path": path, "protein_col": "seq", "smiles_col": "lig"}]


class MergeTests(unittest.TestCase):
    def make_files(self, d):
        a = os.path.join(d, "a.csv")
        write(a, "seq,lig,name,ki\n"
                 "ACDEFGHIK,CCO,P1,10\n"             # 10 nM -> pKi 8: binder
                 "ACDEFGHIK,CCN,P1,5000\n"           # pKi 5.3: below threshold
                 "LMNPQRSTV,CCC,P2,>10000\n"         # censored value: dropped
                 "LMNPQRSTV,CC(=O)O.[Na+],P2,1\n"    # salt stripped, kept
                 "WYWYWYWY,c1ccccc1,P3,20\n"         # kept
                 "AC1,CCC,P4,1\n"                    # bad protein: dropped
                 "WYWYWYWY,C1CC,P3,1\n")             # invalid SMILES: dropped
        b = os.path.join(d, "b.csv")
        write(b, "sequence,smiles\nacdefghik,OCC\nGGGGGGGG,CCCC\n")
        c = os.path.join(d, "c.smi")
        write(c, "smiles id\nCCCCC x\nCCO y\nc1ccccc1 z\n")
        return [
            {"name": "A", "path": a, "protein_col": "seq", "smiles_col": "lig", "name_col": "name",
             "score_col": "ki", "transform": "nM_to_p", "min_score": 7.0},
            {"name": "B", "path": b, "protein_col": "sequence", "smiles_col": "smiles"},
            {"name": "C", "kind": "smiles", "path": c},
        ]

    def test_load_source_filters_and_cleans(self):
        with tempfile.TemporaryDirectory() as d:
            specs = self.make_files(d)
            df, stats = load_source(specs[0])
        self.assertEqual(stats["rows_read"], 7)
        self.assertEqual(stats["after_score_filter"], 5)
        self.assertEqual(stats["valid_rows"], 3)
        self.assertEqual(sorted(df["smiles"]), sorted(["CCO", "CC(=O)O", "c1ccccc1"]))

    def test_merge_dedupes_across_sources(self):
        with tempfile.TemporaryDirectory() as d:
            merged, smiles_only, report = merge_sources(self.make_files(d))
        self.assertEqual(report["pairs_before_dedupe"], 5)
        self.assertEqual(report["pairs_after_dedupe"], 4)
        self.assertEqual(report["pairs_in_multiple_sources"], 1)
        row = merged[(merged["sequence"] == "ACDEFGHIK") & (merged["smiles"] == "CCO")]
        self.assertEqual(row["sources"].iloc[0], "A,B")        # same pair from A and B (OCC == CCO)
        self.assertEqual(smiles_only, {"CCCCC", "CCO", "c1ccccc1"})

    def test_config_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.csv")
            write(p, "s,l,k\nAAA,CCO,1\n")
            base = {"name": "x", "path": p, "protein_col": "s", "smiles_col": "l"}
            with self.assertRaises(ValueError):
                load_source({**base, "score_col": "k"})               # no threshold
            with self.assertRaises(ValueError):
                load_source({**base, "min_score": 7.0})               # threshold, no score_col
            with self.assertRaises(ValueError):
                load_source({**base, "kind": "mystery"})
            with self.assertRaises(ValueError):
                load_source({**base, "score_col": "k", "min_score": 1, "transform": "log"})
            with self.assertRaises(ValueError):
                merge_sources([base, dict(base)])                     # duplicate names

    def test_base_protein_name(self):
        self.assertEqual(base_protein_name("ABL1(E255K)-phosphorylated"), "ABL1")
        self.assertEqual(base_protein_name("abl1-nonphospho"), "ABL1")
        self.assertEqual(base_protein_name("EGFR"), "EGFR")

    def test_split_by_protein_groups(self):
        names = ["ABL1(E255K)", "ABL1-phospho", "ABL1", "EGFR", "SRC", "LCK"]
        seqs = [c * 6 for c in "ACDEFG"]
        rows = [(s, f"{'C' * (k + 1)}", n) for s, n in zip(seqs, names) for k in range(2)]
        df = pd.DataFrame(rows, columns=["sequence", "smiles", "protein_name"])
        abl = set(seqs[:3])
        for seed in range(10):
            tr, te = split_by_protein(df, 0.5, seed, group_by_name=True)
            self.assertEqual(set(tr["sequence"]) & set(te["sequence"]), set())
            in_test = abl & set(te["sequence"])
            self.assertTrue(in_test == set() or in_test == abl)       # variants stay together
            tr2, te2 = split_by_protein(df, 0.5, seed, group_by_name=False)
            self.assertEqual(set(tr2["sequence"]) & set(te2["sequence"]), set())
        tr, te = split_by_protein(df, 0.0)
        self.assertEqual(len(te), 0)
        tr, te = split_by_protein(df, 0.99, group_by_name=True)       # never takes every group
        self.assertGreater(len(tr), 0)
        with self.assertRaises(ValueError):
            split_by_protein(df, 1.0)

    def test_merge_and_split_prevents_ligand_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            specs = alkane_sources(d)
            out = os.path.join(d, "out")
            rep = merge_and_split(specs, out, test_frac=0.34, seed=0)
            tr = pd.read_csv(os.path.join(out, "pairs_train.csv"))
            te = pd.read_csv(os.path.join(out, "pairs_test.csv"))
            pre = [l.strip() for l in open(os.path.join(out, "smiles_pretrain.smi")) if l.strip()]
            vocab = Vocab.load(os.path.join(out, "smiles_vocab.json"))
            self.assertEqual(rep["test_proteins"], 2)
            self.assertEqual(set(tr["sequence"]) & set(te["sequence"]), set())
            self.assertEqual(set(tr["smiles"]) & set(te["smiles"]), set())     # no shared ligand
            self.assertEqual(set(pre) & set(te["smiles"]), set())              # nor in pre-training
            self.assertEqual(rep["train_pairs"] + rep["test_pairs"]
                             + rep["train_pairs_removed_for_test_ligand_overlap"], 12)
            self.assertEqual(rep["train_pairs"], 4)                            # unique alkanes only
            self.assertTrue(vocab.covers(["C", "O"]))

            keep = merge_and_split(specs, os.path.join(d, "out2"), test_frac=0.34, seed=0,
                                   exclude_test_ligands=False)
            self.assertEqual(keep["train_pairs"], 8)                           # CCO kept in training
            self.assertEqual(keep["train_pairs_removed_for_test_ligand_overlap"], 0)

    def test_merge_cli_writes_all_files(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "cfg.json")
            write(cfg, json.dumps({"sources": alkane_sources(d)}))
            out = os.path.join(d, "out")
            with contextlib.redirect_stdout(io.StringIO()):
                merge_main(["--config", cfg, "--out-dir", out, "--test-frac", "0.34"])
            for f in ("pairs_train.csv", "pairs_test.csv", "smiles_pretrain.smi",
                      "smiles_vocab.json", "merge_report.json"):
                self.assertTrue(os.path.exists(os.path.join(out, f)), f)


class ConditioningDiagnosticTests(unittest.TestCase):
    """The diagnostic must detect conditioning when it exists (positive control) and report
    no gap when the model was never shown a protein (negative control)."""

    def fit(self, d, **kw):
        s = train(demo_pairs(), tiny_cfg(os.path.join(d, "m"), epochs=150, d_model=128,
                                         dim_feedforward=256, **kw))
        return load_checkpoint(s["checkpoint"], "cpu")

    def test_detects_conditioning_and_its_absence(self):
        from molgen.diagnostics import conditioning_losses
        pairs = demo_pairs()
        with tempfile.TemporaryDirectory() as d:
            model, pv, sv = self.fit(d)
            r = conditioning_losses(model, pv, sv, pairs)
            self.assertEqual(int(r["n_pairs"]), 33)
            self.assertGreater(r["gap"], 0.5)                    # uses the protein
            self.assertLess(r["own"], r["empty"])
        with tempfile.TemporaryDirectory() as d:
            model, pv, sv = self.fit(d, protein_dropout=1.0)     # never sees a protein
            r = conditioning_losses(model, pv, sv, pairs)
            self.assertLess(abs(r["gap"]), 0.05)                 # ignores the protein

    def test_needs_two_proteins(self):
        from molgen.diagnostics import conditioning_losses
        with tempfile.TemporaryDirectory() as d:
            model, pv, sv = self.fit(d)
            one = [p for p in demo_pairs() if p.protein == demo_pairs()[0].protein]
            with self.assertRaises(ValueError):
                conditioning_losses(model, pv, sv, one)


class ExampleConfigTests(unittest.TestCase):
    def test_example_config_is_valid_and_complete(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "experiments", "merge_config.example.json")
        with open(path, encoding="utf-8") as fh:
            specs = json.load(fh)["sources"]
        names = [s["name"] for s in specs]
        self.assertEqual(len(names), len(set(names)))
        for s in specs:
            self.assertIn(s.get("kind", "pairs"), ("pairs", "smiles"))
            self.assertTrue(s["path"])
            if s.get("kind", "pairs") == "pairs":
                self.assertTrue(s["protein_col"] and s["smiles_col"])
            if "min_score" in s or "max_score" in s:
                self.assertIn("score_col", s)       # a threshold always needs a score column


class StagedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = demo_pairs()
        self.vocab = build_smiles_vocab(clean_pairs(self.pairs))

    def pretrain(self, d, epochs=60):
        uncond = [Pair("", s) for s in DEMO_SMILES]
        return train(uncond, tiny_cfg(os.path.join(d, "pre"), epochs=epochs), vocab=self.vocab)

    def test_pretraining_transfers_to_finetuning(self):
        with tempfile.TemporaryDirectory() as d:
            pre = self.pretrain(d)
            # a deliberately different d_model must be overridden by the checkpoint's
            ft = train(self.pairs, tiny_cfg(os.path.join(d, "ft"), d_model=32, nhead=4,
                                            resume_from=pre["checkpoint"], protein_dropout=0.15))
            # Transfer check: with a negligible learning rate the first-epoch loss is the
            # model's INITIAL loss, so training dynamics cannot blur the comparison.
            init_ft = train(self.pairs, tiny_cfg(os.path.join(d, "i1"), lr=1e-9,
                                                 resume_from=pre["checkpoint"]))
            init_sc = train(self.pairs, tiny_cfg(os.path.join(d, "i2"), lr=1e-9), vocab=self.vocab)
            self.assertLess(init_ft["history"][0]["train_loss"],
                            0.5 * init_sc["history"][0]["train_loss"])
            ck = torch.load(ft["checkpoint"], map_location="cpu", weights_only=True)
            self.assertEqual(ck["smiles_vocab"], self.vocab.itos)
            self.assertEqual(ck["model_config"]["d_model"], 64)
            model, pv, sv = load_checkpoint(ft["checkpoint"], "cpu")        # generation still works
            raw = sample_smiles(model, pv, sv, self.pairs[0].protein, n=3, seed=0)
            self.assertEqual(len(raw), 3)

    def test_resume_actually_loads_pretrained_weights(self):
        with tempfile.TemporaryDirectory() as d:
            pre = self.pretrain(d, epochs=5)
            ft = train(self.pairs, tiny_cfg(os.path.join(d, "ft"), lr=1e-9, resume_from=pre["checkpoint"]))
            a = torch.load(pre["checkpoint"], map_location="cpu", weights_only=True)["model_state"]
            b = torch.load(ft["checkpoint"], map_location="cpu", weights_only=True)["model_state"]
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assertTrue(torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k)

    def test_resume_rejects_conflicting_vocab(self):
        with tempfile.TemporaryDirectory() as d:
            pre = self.pretrain(d, epochs=1)
            other = Vocab.from_tokens([["C", "O"]])
            with self.assertRaises(ValueError):
                train(self.pairs, tiny_cfg(os.path.join(d, "ft"), resume_from=pre["checkpoint"]), vocab=other)
            vp = os.path.join(d, "other.json")
            other.save(vp)
            with self.assertRaises(ValueError):
                train(self.pairs, tiny_cfg(os.path.join(d, "ft2"), resume_from=pre["checkpoint"], vocab_path=vp))

    def test_pairs_outside_fixed_vocab_are_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            pre = self.pretrain(d, epochs=1)
            pairs = self.pairs + [Pair(self.pairs[0].protein, "C[Se]C")]   # [Se] is not in the vocab
            ft = train(pairs, tiny_cfg(os.path.join(d, "ft"), resume_from=pre["checkpoint"]))
            saved = open(os.path.join(d, "ft", "train_smiles.txt")).read().split()
            self.assertNotIn("C[Se]C", saved)
            self.assertEqual(ft["n_train"], len(self.pairs))

    def test_mixing_and_protein_validation_flags_in_train(self):
        uncond = [Pair("", s) for s in DEMO_SMILES]
        with tempfile.TemporaryDirectory() as d:
            s = train(self.pairs + uncond, tiny_cfg(os.path.join(d, "o"), val_frac=0.2,
                                                    max_unconditional_frac=0.2, val_by_protein=True),
                      vocab=self.vocab)
            self.assertEqual(s["n_train"] + s["n_val"], 33 + 8)             # 0.2/0.8 * 33 = 8

    def test_cli_staged_pipeline_from_merged_files(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "cfg.json")
            write(cfg, json.dumps({"sources": alkane_sources(d)}))
            m = os.path.join(d, "merged")
            with contextlib.redirect_stdout(io.StringIO()):
                merge_main(["--config", cfg, "--out-dir", m, "--test-frac", "0.34"])
            common = ["--device", "cpu", "--batch-size", "4", "--d-model", "32", "--nhead", "4",
                      "--num-layers", "1", "--dim-feedforward", "64", "--max-src-len", "32",
                      "--max-tgt-len", "40", "--val-frac", "0"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_main(["--smiles-file", os.path.join(m, "smiles_pretrain.smi"),
                            "--vocab", os.path.join(m, "smiles_vocab.json"),
                            "--epochs", "2", "--out", os.path.join(d, "pre")] + common)
                train_main(["--data", os.path.join(m, "pairs_train.csv"), "--protein-col", "sequence",
                            "--smiles-col", "smiles", "--resume-from", os.path.join(d, "pre", "best.pt"),
                            "--protein-dropout", "0.2", "--val-by-protein", "--epochs", "1",
                            "--out", os.path.join(d, "ft")] + common)
            self.assertTrue(os.path.exists(os.path.join(d, "ft", "best.pt")))

    def test_cli_argument_validation(self):
        for bad in (["--demo", "--protein-dropout", "1.5"],
                    ["--demo", "--max-unconditional-frac", "1.0"],
                    ["--data", "x.csv"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(bad)


if __name__ == "__main__":
    unittest.main()
