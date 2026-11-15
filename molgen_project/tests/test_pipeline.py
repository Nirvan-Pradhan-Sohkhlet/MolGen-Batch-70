import os
import tempfile
import unittest

import torch

from molgen.chem import (
    canonical_smiles,
    clean_smiles,
    evaluate_smiles,
    generation_metrics,
    is_drug_like,
    ring_sane,
    mol_from_smiles,
)
from molgen.data import (
    NULL_PROTEIN,
    Pair,
    PairDataset,
    build_smiles_vocab,
    clean_pairs,
    collate,
    read_fasta_sequence,
    read_pairs_csv,
    read_smiles_only,
    split_pairs,
)
from molgen.demo_data import DEMO_SMILES, demo_pairs
from molgen.generate import build_candidate_table, load_checkpoint, sample_smiles
from molgen.model import ModelConfig, ProteinToSmilesTransformer
from molgen.tokenizer import (
    BOS_ID, EOS_ID, PAD_ID, UNK_ID, Vocab, tokenize_protein, tokenize_smiles,
)
from molgen.train import TrainConfig, train

torch.manual_seed(0)


def tiny_model(src_v=28, tgt_v=40):
    cfg = ModelConfig(src_vocab_size=src_v, tgt_vocab_size=tgt_v, d_model=32, nhead=4,
                      num_encoder_layers=2, num_decoder_layers=2, dim_feedforward=64,
                      dropout=0.0, max_src_len=64, max_tgt_len=32)
    return ProteinToSmilesTransformer(cfg).eval()


class TokenizerTests(unittest.TestCase):
    def test_roundtrip_all_demo_smiles(self):
        for s in DEMO_SMILES:
            self.assertEqual("".join(tokenize_smiles(s)), s)

    def test_two_letter_atoms_and_brackets(self):
        self.assertEqual(tokenize_smiles("ClCBr"), ["Cl", "C", "Br"])
        self.assertEqual(tokenize_smiles("[C@@H](N)[O-]"), ["[C@@H]", "(", "N", ")", "[O-]"])
        self.assertEqual(tokenize_smiles("C%12CC%12"), ["C", "%12", "C", "C", "%12"])

    def test_untokenizable_raises(self):
        with self.assertRaises(ValueError):
            tokenize_smiles("CC!C")

    def test_protein_tokenization_maps_unknown_to_x(self):
        self.assertEqual(tokenize_protein(" acd*1 "), ["A", "C", "D", "X", "X"])

    def test_vocab_encode_decode(self):
        v = Vocab.from_tokens([["C", "C", "O"], ["N"]])
        ids = v.encode(["C", "O", "N"])
        self.assertEqual(ids[0], BOS_ID)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertEqual(v.decode(ids), ["C", "O", "N"])
        self.assertEqual(v.encode(["??"])[1], UNK_ID)

    def test_encode_truncation_keeps_bos_eos(self):
        v = Vocab.protein()
        ids = v.encode(list("ACDEFGHIK"), max_len=5)
        self.assertEqual(len(ids), 5)
        self.assertEqual((ids[0], ids[-1]), (BOS_ID, EOS_ID))

    def test_decode_stops_at_eos(self):
        v = Vocab.from_tokens([["C", "O"]])
        c, o = v.stoi["C"], v.stoi["O"]
        self.assertEqual(v.decode([BOS_ID, c, EOS_ID, o, PAD_ID]), ["C"])


class ChemTests(unittest.TestCase):
    def test_validity(self):
        self.assertIsNotNone(mol_from_smiles("CC(=O)Oc1ccccc1C(=O)O"))
        self.assertIsNone(mol_from_smiles("C1CC"))       # unclosed ring
        self.assertIsNone(mol_from_smiles(""))           # empty
        self.assertIsNone(mol_from_smiles("   "))
        self.assertIsNone(mol_from_smiles("not smiles"))

    def test_canonicalisation_is_consistent(self):
        self.assertEqual(canonical_smiles("OCC"), canonical_smiles("CCO"))

    def test_clean_smiles_strips_salt(self):
        self.assertEqual(clean_smiles("CC(=O)O.[Na+].[Cl-]"), canonical_smiles("CC(=O)O"))

    def test_all_demo_molecules_valid(self):
        bad = [s for s in DEMO_SMILES if mol_from_smiles(s) is None]
        self.assertEqual(bad, [])

    def test_properties_aspirin(self):
        ev = evaluate_smiles("CC(=O)Oc1ccccc1C(=O)O")
        self.assertAlmostEqual(ev["mol_wt"], 180.16, places=1)
        self.assertEqual(ev["hbd"], 1)
        self.assertEqual(ev["lipinski_violations"], 0)
        self.assertTrue(0 < ev["qed"] < 1)
        self.assertTrue(is_drug_like(ev))

    def test_big_molecule_fails_filters(self):
        # long greasy alkane: logP and QED fail
        ev = evaluate_smiles("C" * 40)
        self.assertFalse(is_drug_like(ev))

    def test_metrics(self):
        gen = ["CCO", "OCC", "c1ccccc1", "C1CC", "", "CC(=O)Oc1ccccc1C(=O)O"]
        m = generation_metrics(gen, reference={canonical_smiles("CCO")})
        self.assertAlmostEqual(m["validity"], 4 / 6)
        self.assertAlmostEqual(m["uniqueness"], 3 / 4)       # CCO == OCC
        self.assertAlmostEqual(m["novelty"], 2 / 3)          # CCO is in reference
        self.assertEqual(generation_metrics([])["validity"], 0.0)
        self.assertEqual(generation_metrics(["C1CC"])["uniqueness"], 0.0)


class DataTests(unittest.TestCase):
    def test_clean_pairs(self):
        pairs = [
            Pair("acdef", "CCO"),
            Pair("ACDEF", "OCC"),           # duplicate after canonicalisation + upper-casing
            Pair("ACDEF", "C1CC"),          # invalid
            Pair("AC1DE", "CCN"),           # bad protein
            Pair("ACDEF", "C" * 50),        # too long for max_smiles_tokens=10
            Pair(NULL_PROTEIN, "CCC"),      # unconditional example
        ]
        out = clean_pairs(pairs, max_smiles_tokens=10)
        self.assertEqual([(p.protein, p.smiles) for p in out],
                         [("ACDEF", "CCO"), ("", "CCC")])

    def test_split(self):
        pairs = demo_pairs()
        tr, va = split_pairs(pairs, 0.1, seed=1)
        self.assertEqual(len(tr) + len(va), len(pairs))
        self.assertGreaterEqual(len(va), 1)
        self.assertEqual(set(map(str, tr)) & set(map(str, va)), set())
        tr2, va2 = split_pairs(pairs[:5], 0.5)
        self.assertEqual((len(tr2), len(va2)), (5, 0))

    def test_dataset_and_collate(self):
        pairs = clean_pairs(demo_pairs())
        pv, sv = Vocab.protein(), build_smiles_vocab(pairs)
        ds = PairDataset(pairs, pv, sv, max_src_len=32, max_tgt_len=128)
        src, tgt = collate([ds[0], ds[1], ds[2]])
        self.assertEqual(src.shape[0], 3)
        self.assertLessEqual(src.shape[1], 32)
        self.assertTrue((tgt[:, 0] == BOS_ID).all())
        # every row contains exactly one EOS
        self.assertTrue(((tgt == EOS_ID).sum(dim=1) == 1).all())

    def test_dataset_rejects_overlong_smiles(self):
        pairs = clean_pairs([Pair("ACD", "C" * 50)], max_smiles_tokens=100)
        with self.assertRaises(ValueError):
            PairDataset(pairs, Vocab.protein(), build_smiles_vocab(pairs), 16, 10)

    def test_file_readers(self):
        with tempfile.TemporaryDirectory() as d:
            csv = os.path.join(d, "x.csv")
            with open(csv, "w") as fh:
                fh.write("seq,lig,other\nACDE,CCO,1\n,CCN,2\nACDE,,3\n")
            got = read_pairs_csv(csv, "seq", "lig")
            self.assertEqual(got, [Pair("ACDE", "CCO")])     # rows with NaN dropped

            smi = os.path.join(d, "z.smi")
            with open(smi, "w") as fh:
                fh.write("smiles zinc_id\nCCO ZINC1\n\nCCN ZINC2\n")
            got = read_smiles_only(smi)
            self.assertEqual([p.smiles for p in got], ["smiles", "CCO", "CCN"])
            self.assertEqual(clean_pairs(got), [Pair("", "CCO"), Pair("", "CCN")])

            fa = os.path.join(d, "p.fasta")
            with open(fa, "w") as fh:
                fh.write(">sp|1\nMKTA\nYIAK\n>sp|2\nGGGG\n")
            self.assertEqual(read_fasta_sequence(fa), "MKTAYIAK")


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.m = tiny_model()

    def test_forward_shapes_and_finite(self):
        src = torch.randint(4, 28, (3, 10))
        tgt = torch.randint(4, 40, (3, 7))
        out = self.m(src, tgt)
        self.assertEqual(out.shape, (3, 7, 40))
        self.assertTrue(torch.isfinite(out).all())

    def test_decoder_is_causal(self):
        """Changing a later target token must not change logits at earlier positions."""
        src = torch.randint(4, 28, (2, 8))
        a = torch.randint(4, 40, (2, 9))
        b = a.clone()
        b[:, 6:] = (b[:, 6:] + 1) % 36 + 4
        with torch.no_grad():
            la, lb = self.m(src, a), self.m(src, b)
        self.assertTrue(torch.allclose(la[:, :6], lb[:, :6], atol=1e-5))
        self.assertFalse(torch.allclose(la[:, 6:], lb[:, 6:], atol=1e-5))

    def test_source_padding_is_ignored(self):
        """Padding the source with PAD tokens must not change the output."""
        src = torch.randint(4, 28, (1, 8))
        padded = torch.cat([src, torch.full((1, 5), PAD_ID)], dim=1)
        tgt = torch.randint(4, 40, (1, 6))
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.m(src, tgt), self.m(padded, tgt), atol=1e-5))

    def test_target_padding_does_not_leak_backwards(self):
        src = torch.randint(4, 28, (1, 8))
        tgt = torch.randint(4, 40, (1, 5))
        padded = torch.cat([tgt, torch.full((1, 4), PAD_ID)], dim=1)
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.m(src, tgt), self.m(src, padded)[:, :5], atol=1e-5))

    def test_generate_contract(self):
        src = torch.randint(4, 28, (4, 8))
        ids = self.m.generate(src, max_len=12, temperature=1.0, top_k=5)
        self.assertEqual(ids.size(0), 4)
        self.assertLessEqual(ids.size(1), 12)
        self.assertTrue((ids[:, 0] == BOS_ID).all())
        body = ids[:, 1:]
        self.assertFalse((body == BOS_ID).any())
        self.assertFalse((body == UNK_ID).any())
        for row in ids.tolist():                  # nothing but PAD after the first EOS
            if EOS_ID in row:
                tail = row[row.index(EOS_ID) + 1:]
                self.assertTrue(all(t == PAD_ID for t in tail))

    def test_generate_greedy_deterministic_and_respects_max_len(self):
        src = torch.randint(4, 28, (2, 8))
        a = self.m.generate(src, temperature=0)
        b = self.m.generate(src, temperature=0)
        self.assertTrue(torch.equal(a, b))
        self.assertLessEqual(a.size(1), self.m.cfg.max_tgt_len)
        long = self.m.generate(src, max_len=10_000, temperature=0)   # clamped
        self.assertLessEqual(long.size(1), self.m.cfg.max_tgt_len)

    def test_generate_seed_reproducible(self):
        src = torch.randint(4, 28, (3, 8))
        g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
        a = self.m.generate(src, generator=g1)
        b = self.m.generate(src, generator=g2)
        self.assertTrue(torch.equal(a, b))

    def test_generate_restores_training_mode(self):
        self.m.train()
        self.m.generate(torch.randint(4, 28, (1, 5)), max_len=4)
        self.assertTrue(self.m.training)

    def test_gradients_flow(self):
        self.m.train()
        src = torch.randint(4, 28, (2, 6))
        tgt = torch.randint(4, 40, (2, 6))
        loss = torch.nn.functional.cross_entropy(self.m(src, tgt[:, :-1]).reshape(-1, 40),
                                                 tgt[:, 1:].reshape(-1))
        loss.backward()
        missing = [n for n, p in self.m.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])

    def test_bad_config_rejected(self):
        with self.assertRaises(ValueError):
            ProteinToSmilesTransformer(ModelConfig(10, 10, d_model=30, nhead=4))


class EndToEndTests(unittest.TestCase):
    def test_train_checkpoint_generate(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = TrainConfig(out_dir=d, epochs=40, batch_size=8, lr=2e-3, d_model=64, nhead=4,
                              num_layers=2, dim_feedforward=128, dropout=0.0,
                              max_src_len=96, max_tgt_len=100, log_every=1000, device="cpu")
            summary = train(demo_pairs(), cfg)
            h = summary["history"]
            self.assertLess(h[-1]["train_loss"], h[0]["train_loss"] * 0.7)
            self.assertTrue(all(map(lambda r: r["train_loss"] == r["train_loss"], h)))  # no NaN
            self.assertTrue(os.path.exists(summary["checkpoint"]))
            self.assertTrue(os.path.exists(os.path.join(d, "train_smiles.txt")))

            model, pv, sv = load_checkpoint(summary["checkpoint"], "cpu")
            raw = sample_smiles(model, pv, sv, demo_pairs()[0].protein, n=10,
                                temperature=0.8, top_k=10, batch_size=4, seed=1)
            self.assertEqual(len(raw), 10)
            self.assertTrue(all(isinstance(s, str) for s in raw))
            raw2 = sample_smiles(model, pv, sv, demo_pairs()[0].protein, n=10,
                                 temperature=0.8, top_k=10, batch_size=4, seed=1)
            self.assertEqual(raw, raw2)                       # seeded => reproducible
            table = build_candidate_table(raw)
            self.assertEqual(len(table), table["smiles"].nunique())

    def test_overfit_reproduces_conditioned_molecules(self):
        """Strongest correctness check: after memorising the demo set, sampling must give
        (almost always) valid molecules that belong to the protein we conditioned on.
        This fails if training/inference disagree (mask leaks, broken conditioning)."""
        from molgen.chem import canonical_smiles
        pairs = demo_pairs()
        with tempfile.TemporaryDirectory() as d:
            cfg = TrainConfig(out_dir=d, epochs=300, batch_size=8, lr=1e-3, d_model=128, nhead=4,
                              num_layers=2, dim_feedforward=256, dropout=0.0, val_frac=0.0,
                              max_src_len=96, max_tgt_len=100, log_every=10**6, device="cpu")
            summary = train(pairs, cfg)
            model, pv, sv = load_checkpoint(summary["checkpoint"], "cpu")
            for idx in range(3):
                protein = pairs[idx].protein
                expected = {canonical_smiles(p.smiles) for p in pairs if p.protein == protein}
                raw = sample_smiles(model, pv, sv, protein, 60, temperature=0.5, top_k=5, seed=0)
                valid = [c for c in map(canonical_smiles, raw) if c]
                self.assertGreaterEqual(len(valid) / len(raw), 0.9)
                self.assertGreaterEqual(sum(v in expected for v in valid) / len(valid), 0.9)

    def test_train_rejects_too_little_data(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                train([Pair("ACD", "CCO")], TrainConfig(out_dir=d, epochs=1, device="cpu"))

    def test_unconditional_pairs_train(self):
        pairs = [Pair(NULL_PROTEIN, s) for s in DEMO_SMILES[:12]]
        with tempfile.TemporaryDirectory() as d:
            cfg = TrainConfig(out_dir=d, epochs=2, batch_size=4, d_model=32, nhead=4,
                              num_layers=1, dim_feedforward=64, max_src_len=16,
                              max_tgt_len=100, log_every=1000, device="cpu")
            self.assertIn("checkpoint", train(pairs, cfg))


class TestRingSanity(unittest.TestCase):
    def _mol(self, smi):
        from rdkit import Chem
        return Chem.MolFromSmiles(smi)

    def test_ordinary_rings_pass(self):
        for smi in ["c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "C1CC1", "c1ccoc1", "C1CCCCCC1", "c1ccc2[nH]ccc2c1"]:
            self.assertTrue(ring_sane(self._mol(smi)), smi)

    def test_odd_rings_fail(self):
        for smi, why in [("C1=CC1", "cyclopropene"), ("C1=CC=C1", "cyclobutadiene"),
                         ("C1CCCCCCCC1", "9-membered ring"), ("c1ccccccc1", "aromatic 7-ring")]:
            m = self._mol(smi)
            self.assertIsNotNone(m, smi)
            self.assertFalse(ring_sane(m), why)

    def test_drug_like_uses_ring_screen(self):
        ev = evaluate_smiles("CC(=O)Oc1ccccc1C(=O)O")
        self.assertTrue(ev["ring_sane"] and is_drug_like(ev))
        bad = dict(ev, ring_sane=False)
        self.assertFalse(is_drug_like(bad))
        self.assertTrue(is_drug_like(bad, require_ring_sane=False))
        legacy = {k: v for k, v in ev.items() if k != "ring_sane"}  # dict without the key: not rejected
        self.assertTrue(is_drug_like(legacy))


if __name__ == "__main__":
    unittest.main()

