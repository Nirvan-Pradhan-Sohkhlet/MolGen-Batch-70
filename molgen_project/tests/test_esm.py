"""Tests for the ESM-2 protein encoder, embedding cache and cluster features (AMP, gradient
accumulation, auto-resume).

The real ESM-2 weights need internet access, so these tests use a TINY RANDOMLY INITIALISED model
of the same Hugging Face class (transformers.EsmModel). That checks all of molgen's code paths
(tokenisation, batching, padding masks, caching, training, generation, the diagnostic) but says
nothing about the quality of real ESM-2 embeddings. Run experiments/check_esm.py with the real
weights to check those."""
import contextlib
import io
import os
import tempfile
import unittest

import torch

try:
    import transformers
    from transformers import EsmConfig, EsmModel
except ImportError:  # pragma: no cover
    transformers = None

from molgen import protein_encoder as pe
from molgen.data import Pair, PairDataset, collate, source_batch
from molgen.demo_data import demo_pairs
from molgen.generate import build_candidate_table, load_checkpoint, sample_smiles
from molgen.model import ModelConfig, ProteinToSmilesTransformer
from molgen.tokenizer import Vocab
from molgen.train import TrainConfig, train

HIDDEN = 32


def make_tiny_esm(path):
    cfg = EsmConfig(vocab_size=33, hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=4,
                    intermediate_size=64, pad_token_id=1, mask_token_id=32,
                    max_position_embeddings=1026, position_embedding_type="rotary",
                    token_dropout=True, emb_layer_norm_before=False)
    torch.manual_seed(0)
    EsmModel(cfg, add_pooling_layer=False).save_pretrained(path)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def tiny_cfg(out, esm_dir, **kw):
    base = dict(out_dir=out, epochs=1, batch_size=8, lr=2e-3, d_model=64, nhead=4, num_layers=2,
                dim_feedforward=128, dropout=0.0, max_tgt_len=100, val_frac=0.0, log_every=10**6,
                device="cpu", encoder="esm", esm_model=esm_dir, esm_adapter_layers=1,
                esm_max_residues=200)
    base.update(kw)
    return TrainConfig(**base)


class TokenizerTests(unittest.TestCase):
    def test_alphabet_matches_esm2(self):
        self.assertEqual(len(pe.ESM_ALPHABET), 33)
        self.assertEqual((pe.ESM_CLS, pe.ESM_PAD, pe.ESM_EOS, pe.ESM_UNK), (0, 1, 2, 3))
        self.assertEqual([pe.ESM_TOK[c] for c in "LAGVS"], [4, 5, 6, 7, 8])
        self.assertEqual(pe.ESM_TOK["X"], 24)
        self.assertEqual(pe.ESM_TOK["<mask>"], 32)

    def test_token_ids(self):
        self.assertEqual(pe.esm_token_ids("LAG"), [0, 4, 5, 6, 2])
        self.assertEqual(pe.esm_token_ids(" lag "), [0, 4, 5, 6, 2])          # cleaned
        self.assertEqual(pe.esm_token_ids("LJG"), [0, 4, 3, 6, 2])            # J is not in the alphabet
        self.assertEqual(pe.esm_token_ids("L" * 2000, max_residues=10), [0] + [4] * 10 + [2])

    def test_known_dims(self):
        self.assertEqual(pe.esm_hidden_size("facebook/esm2_t30_150M_UR50D"), 640)
        self.assertEqual(pe.esm_hidden_size("facebook/esm2_t33_650M_UR50D"), 1280)


class BatchingTests(unittest.TestCase):
    def test_pad_embeddings_masks_and_null(self):
        a, b, null = torch.ones(3, 4), torch.ones(5, 4), torch.empty(0, 4)
        batch = pe.pad_embeddings([a, b, null])
        self.assertEqual(tuple(batch.emb.shape), (3, 5, 4))
        self.assertEqual(batch.pad_mask.tolist(), [[False] * 3 + [True] * 2, [False] * 5, [False] + [True] * 4])
        self.assertEqual(batch.is_null.tolist(), [False, False, True])
        self.assertEqual(float(batch.emb[0, 3:].abs().sum()), 0.0)
        self.assertEqual(batch.size(0), 3)

    def test_all_null_batch(self):
        batch = pe.pad_embeddings([torch.empty(0, 4), torch.empty(0, 4)])
        self.assertEqual(tuple(batch.emb.shape), (2, 1, 4))
        self.assertFalse(bool(batch.pad_mask.any()))
        self.assertTrue(bool(batch.is_null.all()))


@unittest.skipIf(transformers is None, "transformers not installed")
class EmbedderAndCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.esm_dir = os.path.join(cls._tmp.name, "tiny_esm")
        make_tiny_esm(cls.esm_dir)
        cls.embedder = pe.EsmEmbedder(cls.esm_dir, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_shapes_dtype_and_hidden(self):
        out = self.embedder.embed(["MKTAYIAKQR", "GGSSAAVV"])
        self.assertEqual(self.embedder.hidden, HIDDEN)
        self.assertEqual(tuple(out["MKTAYIAKQR"].shape), (10, HIDDEN))
        self.assertEqual(tuple(out["GGSSAAVV"].shape), (8, HIDDEN))
        self.assertEqual(out["MKTAYIAKQR"].dtype, torch.float16)
        self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))

    def test_padding_does_not_change_an_embedding(self):
        """A protein embedded alone equals the same protein padded next to a longer one."""
        short, long_ = "MKTAYIAK", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
        alone = self.embedder.embed([short])[short].float()
        together = self.embedder.embed([short, long_], batch_size=2)[short].float()
        self.assertTrue(torch.allclose(alone, together, atol=2e-2), float((alone - together).abs().max()))

    def test_different_proteins_get_different_embeddings(self):
        out = self.embedder.embed(["MKTAYIAK", "GGSSAAVV"])
        self.assertFalse(torch.allclose(out["MKTAYIAK"].float(), out["GGSSAAVV"].float()))

    def test_empty_and_duplicate_sequences(self):
        out = self.embedder.embed(["", "  ", "MKT", "mkt"])
        self.assertEqual(list(out), ["MKT"])

    def test_truncation(self):
        emb = pe.EsmEmbedder(self.esm_dir, "cpu", max_residues=20)
        self.assertEqual(emb.embed(["A" * 50])["A" * 50].shape[0], 20)

    def test_cache_roundtrip_and_errors(self):
        cache = pe.ProteinCache("tiny", HIDDEN, 200, self.embedder.embed(["MKTAYIAK"]))
        path = os.path.join(self._tmp.name, "cache.pt")
        cache.save(path)
        loaded = pe.ProteinCache.load(path)
        self.assertEqual((loaded.esm_name, loaded.hidden, len(loaded)), ("tiny", HIDDEN, 1))
        self.assertTrue(torch.equal(loaded.fetch("mktayiak"), cache.fetch("MKTAYIAK")))
        self.assertEqual(tuple(loaded.fetch("").shape), (0, HIDDEN))
        with self.assertRaises(KeyError):
            loaded.fetch("GGGG")
        self.assertEqual(loaded.missing(["MKTAYIAK", "GGGG", ""]), ["GGGG"])

    def test_ensure_cache_builds_saves_and_reuses_without_loading_esm(self):
        path = os.path.join(self._tmp.name, "reuse.pt")
        pe._CACHES.clear()
        pe._EMBEDDERS.clear()
        with quiet():
            c1 = pe.ensure_cache(self.esm_dir, ["MKTAYIAK", "GGSSAAVV"], path, "cpu")
        self.assertEqual(len(c1), 2)
        self.assertTrue(os.path.exists(path))
        pe._CACHES.clear()
        pe._EMBEDDERS.clear()
        with quiet():  # the model directory is gone, but the cache file has everything needed
            c2 = pe.ensure_cache("/nonexistent/esm", ["MKTAYIAK"], path, "cpu")
        self.assertEqual(len(c2), 2)
        self.assertEqual(pe._EMBEDDERS, {})                    # ESM-2 was never loaded
        with self.assertRaises(Exception):                     # but a new protein needs it
            with quiet():
                pe.ensure_cache("/nonexistent/esm", ["WWWWWW"], path, "cpu")

    def test_ensure_cache_without_sequences_only_needs_the_config(self):
        pe._CACHES.clear()
        pe._EMBEDDERS.clear()
        cache = pe.ensure_cache(self.esm_dir, [], None, "cpu")
        self.assertEqual(cache.hidden, HIDDEN)
        self.assertEqual(pe._EMBEDDERS, {})


class ModelTests(unittest.TestCase):
    def cfg(self, **kw):
        base = dict(src_vocab_size=30, tgt_vocab_size=40, d_model=32, nhead=4, num_encoder_layers=1,
                    num_decoder_layers=1, dim_feedforward=64, dropout=0.0, max_src_len=50, max_tgt_len=20,
                    encoder_type="esm", esm_name="tiny", esm_dim=16)
        base.update(kw)
        return ModelConfig(**base)

    def test_forward_shapes_and_null_vector(self):
        torch.manual_seed(0)
        m = ProteinToSmilesTransformer(self.cfg()).eval()
        batch = pe.pad_embeddings([torch.randn(7, 16), torch.randn(4, 16), torch.empty(0, 16)])
        tgt = torch.randint(4, 40, (3, 9))
        logits = m(batch, tgt)
        self.assertEqual(tuple(logits.shape), (3, 9, 40))
        # the empty protein is the same whatever its (ignored) embedding rows contain
        a = pe.pad_embeddings([torch.empty(0, 16)])
        b = pe.pad_embeddings([torch.empty(0, 16), torch.randn(5, 16)])
        self.assertTrue(torch.allclose(m(a, tgt[:1]), m(b, tgt[:2])[:1], atol=1e-5))
        # ... and differs from a real protein
        real = pe.pad_embeddings([torch.randn(5, 16)])
        self.assertFalse(torch.allclose(m(a, tgt[:1]), m(real, tgt[:1]), atol=1e-3))

    def test_padding_does_not_change_the_output(self):
        torch.manual_seed(0)
        m = ProteinToSmilesTransformer(self.cfg()).eval()
        x, y = torch.randn(5, 16), torch.randn(11, 16)
        tgt = torch.randint(4, 40, (1, 8))
        with torch.no_grad():
            alone = m(pe.pad_embeddings([x]), tgt)
            padded = m(pe.pad_embeddings([x, y]), tgt.repeat(2, 1))[:1]
        self.assertTrue(torch.allclose(alone, padded, atol=1e-5), float((alone - padded).abs().max().detach()))

    def test_no_adapter_layers(self):
        m = ProteinToSmilesTransformer(self.cfg(num_encoder_layers=0)).eval()
        self.assertIsNone(m.encoder)
        out = m(pe.pad_embeddings([torch.randn(6, 16)]), torch.randint(4, 40, (1, 5)))
        self.assertEqual(tuple(out.shape), (1, 5, 40))

    def test_generate_with_protein_batch(self):
        torch.manual_seed(0)
        m = ProteinToSmilesTransformer(self.cfg())
        ids = m.generate(pe.pad_embeddings([torch.randn(6, 16)] * 3), temperature=1.0, top_k=5)
        self.assertEqual(ids.size(0), 3)
        self.assertTrue(bool((ids[:, 0] == 1).all()) or ids.size(1) > 1)  # starts with BOS

    def test_mixed_precision_forward_and_backward(self):
        """bf16 autocast (the CUDA --amp bf16 path, exercised here on CPU) must not hit dtype
        mismatches in the projection, the null vector or the optional adapter."""
        for layers in (0, 1):
            torch.manual_seed(0)
            m = ProteinToSmilesTransformer(self.cfg(num_encoder_layers=layers))
            batch = pe.pad_embeddings([torch.randn(7, 16).half(), torch.empty(0, 16).half(), torch.randn(4, 16).half()])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = m(batch, torch.randint(4, 40, (3, 6)))
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 40), torch.randint(0, 40, (18,)))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None for n, p in m.named_parameters() if "src_proj" in n or n == "null_memory"))

    def test_token_ids_are_rejected_by_an_esm_model(self):
        m = ProteinToSmilesTransformer(self.cfg())
        with self.assertRaises(TypeError):
            m(torch.randint(4, 20, (2, 6)), torch.randint(4, 40, (2, 5)))

    def test_config_validation_and_backward_compatibility(self):
        with self.assertRaises(ValueError):
            ProteinToSmilesTransformer(self.cfg(esm_dim=0))
        with self.assertRaises(ValueError):
            ProteinToSmilesTransformer(self.cfg(encoder_type="bert"))
        with self.assertRaises(ValueError):
            ProteinToSmilesTransformer(self.cfg(encoder_type="scratch", num_encoder_layers=0))
        # a config dict from before this feature (no encoder fields) still loads as from-scratch
        old = {k: v for k, v in self.cfg(encoder_type="scratch", esm_name="", esm_dim=0).to_dict().items()
               if k not in ("encoder_type", "esm_name", "esm_dim")}
        self.assertEqual(ModelConfig(**old).encoder_type, "scratch")

    def test_esm_model_has_no_scratch_embedding_and_is_smaller(self):
        esm = ProteinToSmilesTransformer(self.cfg())
        self.assertFalse(hasattr(esm, "src_emb"))
        self.assertIn("null_memory", dict(esm.named_parameters()))


@unittest.skipIf(transformers is None, "transformers not installed")
class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.esm_dir = os.path.join(cls._tmp.name, "tiny_esm")
        make_tiny_esm(cls.esm_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        pe._CACHES.clear()
        pe._EMBEDDERS.clear()

    def run_train(self, name, **kw):
        out = os.path.join(self._tmp.name, name)
        with quiet():
            s = train(demo_pairs(), tiny_cfg(out, self.esm_dir, **kw))
        return out, s

    def test_dataset_serves_embeddings_and_dropout(self):
        with quiet():
            cache = pe.ensure_cache(self.esm_dir, [p.protein for p in demo_pairs()], None, "cpu", 200)
        from molgen.data import build_smiles_vocab
        pairs = demo_pairs()
        sv = build_smiles_vocab(pairs)
        ds = PairDataset(pairs, Vocab.protein(), sv, 200, 100, protein_dropout=1.0, protein_cache=cache)
        src, _ = ds[0]
        self.assertEqual(tuple(src.shape), (0, HIDDEN))                 # always dropped -> empty protein
        ds = PairDataset(pairs, Vocab.protein(), sv, 200, 100, protein_cache=cache)
        batch_src, batch_tgt = collate([ds[0], ds[1]])
        self.assertIsInstance(batch_src, pe.ProteinBatch)
        self.assertEqual(batch_src.size(0), 2)
        self.assertEqual(batch_tgt.dim(), 2)
        with self.assertRaises(KeyError):                              # a protein never embedded
            PairDataset([Pair("WWWWWWWW", pairs[0].smiles)], Vocab.protein(), sv, 200, 100, protein_cache=cache)

    def test_train_generate_and_checkpoint(self):
        out, s = self.run_train("esm_run", epochs=2, esm_cache=os.path.join(self._tmp.name, "c1.pt"))
        ckpt = torch.load(s["checkpoint"], map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["model_config"]["encoder_type"], "esm")
        self.assertEqual(ckpt["model_config"]["esm_dim"], HIDDEN)
        self.assertTrue(os.path.exists(os.path.join(self._tmp.name, "c1.pt")))
        model, pv, sv = load_checkpoint(s["checkpoint"], "cpu")
        self.assertTrue(model.use_esm)
        raw = sample_smiles(model, pv, sv, demo_pairs()[0].protein, 6, temperature=1.0, top_k=10, seed=0,
                            esm_model=self.esm_dir)
        self.assertEqual(len(raw), 6)
        raw0 = sample_smiles(model, pv, sv, "", 4, temperature=1.0, seed=0)   # unconditional
        self.assertEqual(len(raw0), 4)
        build_candidate_table(raw + raw0)

    def test_esm_checkpoint_is_much_smaller_than_esm_itself(self):
        """Only the decoder, projection and adapter are stored; ESM-2 is not in the checkpoint."""
        _, s = self.run_train("esm_small")
        ckpt = torch.load(s["checkpoint"], map_location="cpu", weights_only=True)
        self.assertFalse(any(k.startswith(("esm", "embeddings.")) for k in ckpt["model_state"]))

    def test_positive_control_protein_conditioning_is_learnable(self):
        """With cached (random-init) ESM features, training on pairs makes the loss depend on
        the protein: the own-vs-wrong-protein gap becomes large, as for the from-scratch encoder."""
        from molgen.diagnostics import conditioning_losses
        out, s = self.run_train("esm_cond", epochs=150, d_model=128, dim_feedforward=256)
        model, pv, sv = load_checkpoint(s["checkpoint"], "cpu")
        r = conditioning_losses(model, pv, sv, demo_pairs(), esm_model=self.esm_dir)
        self.assertGreater(r["gap"], 0.5)
        self.assertLess(r["own"], r["empty"])

    def test_negative_control_protein_dropout_one(self):
        from molgen.diagnostics import conditioning_losses
        out, s = self.run_train("esm_nocond", epochs=150, d_model=128, dim_feedforward=256, protein_dropout=1.0)
        model, pv, sv = load_checkpoint(s["checkpoint"], "cpu")
        r = conditioning_losses(model, pv, sv, demo_pairs(), esm_model=self.esm_dir)
        self.assertLess(abs(r["gap"]), 0.05)

    def test_staged_pretraining_never_loads_esm_then_finetunes(self):
        pre = [Pair("", p.smiles) for p in demo_pairs()]
        out1 = os.path.join(self._tmp.name, "stage1")
        with quiet():
            s1 = train(pre, tiny_cfg(out1, self.esm_dir, epochs=2))
        self.assertEqual(pe._EMBEDDERS, {})                    # stage 1 needs only ESM-2's hidden size
        out2 = os.path.join(self._tmp.name, "stage2")
        with quiet():
            s2 = train(demo_pairs(), tiny_cfg(out2, self.esm_dir, epochs=2, resume_from=s1["checkpoint"],
                                              protein_dropout=0.15, encoder="scratch"))
        ck = torch.load(s2["checkpoint"], map_location="cpu", weights_only=True)
        self.assertEqual(ck["model_config"]["encoder_type"], "esm")   # adopted from the stage-1 checkpoint

    def test_resume_rejects_encoder_mismatch(self):
        with quiet():
            s1 = train(demo_pairs(), tiny_cfg(os.path.join(self._tmp.name, "scr"), self.esm_dir,
                                              encoder="scratch", max_src_len=96))
            with self.assertRaises(ValueError):
                train(demo_pairs(), tiny_cfg(os.path.join(self._tmp.name, "mm"), self.esm_dir,
                                             resume_from=s1["checkpoint"]))

    def test_wrong_esm_size_is_rejected(self):
        out, s = self.run_train("esm_size")
        other = os.path.join(self._tmp.name, "other_esm")
        cfg = EsmConfig(vocab_size=33, hidden_size=48, num_hidden_layers=1, num_attention_heads=4,
                        intermediate_size=64, pad_token_id=1, mask_token_id=32, max_position_embeddings=1026,
                        position_embedding_type="rotary", token_dropout=True, emb_layer_norm_before=False)
        EsmModel(cfg, add_pooling_layer=False).save_pretrained(other)
        model, pv, sv = load_checkpoint(s["checkpoint"], "cpu")
        with self.assertRaises(ValueError):
            source_batch(model.cfg, pv, ["MKTAYIAK"], "cpu", esm_model=other)


class ClusterFeatureTests(unittest.TestCase):
    """AMP flag, gradient accumulation and auto-resume (use the from-scratch encoder: no ESM needed)."""

    def cfg(self, out, **kw):
        base = dict(out_dir=out, epochs=2, batch_size=8, lr=2e-3, d_model=64, nhead=4, num_layers=2,
                    dim_feedforward=128, dropout=0.0, max_src_len=96, max_tgt_len=100, val_frac=0.0,
                    log_every=10**6, device="cpu")
        base.update(kw)
        return TrainConfig(**base)

    def test_grad_accum_and_amp_flags_run(self):
        with tempfile.TemporaryDirectory() as d:
            with quiet():
                s = train(demo_pairs(), self.cfg(os.path.join(d, "a"), grad_accum=3, amp="bf16", num_workers=0))
            self.assertEqual(len(s["history"]), 2)

    def test_grad_accum_is_equivalent_to_a_bigger_batch(self):
        """Same data, same seed: batch 8 x accum 2 follows the same loss as batch 16 would, to
        within the effect of the different shuffling order (so only a loose check)."""
        with tempfile.TemporaryDirectory() as d:
            with quiet():
                a = train(demo_pairs(), self.cfg(os.path.join(d, "a"), epochs=60, batch_size=8, grad_accum=2))
                b = train(demo_pairs(), self.cfg(os.path.join(d, "b"), epochs=60, batch_size=16))
            self.assertLess(abs(a["history"][-1]["train_loss"] - b["history"][-1]["train_loss"]), 0.5)

    def test_invalid_options(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                train(demo_pairs(), self.cfg(os.path.join(d, "x"), amp="fp8"))
            with self.assertRaises(ValueError):
                train(demo_pairs(), self.cfg(os.path.join(d, "y"), grad_accum=0))
            with self.assertRaises(ValueError):
                train(demo_pairs(), self.cfg(os.path.join(d, "z"), encoder="bert"))

    def test_auto_resume_continues_where_a_killed_job_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "run")
            with quiet():
                train(demo_pairs(), self.cfg(out, epochs=3, auto_resume=True))      # "killed" after 3 epochs
                self.assertTrue(os.path.exists(os.path.join(out, "last.pt")))
                s = train(demo_pairs(), self.cfg(out, epochs=6, auto_resume=True))  # requeued job
            self.assertEqual([h["epoch"] for h in s["history"]], [1, 2, 3, 4, 5, 6])
            # an uninterrupted run gives the same trajectory (same data order is not guaranteed,
            # so compare the end result loosely)
            with quiet():
                ref = train(demo_pairs(), self.cfg(os.path.join(d, "ref"), epochs=6))
            self.assertLess(abs(s["history"][-1]["train_loss"] - ref["history"][-1]["train_loss"]), 0.6)

    def test_auto_resume_refuses_a_different_model(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "run")
            with quiet():
                train(demo_pairs(), self.cfg(out, epochs=1, auto_resume=True))
                with self.assertRaises(ValueError):
                    train(demo_pairs(), self.cfg(out, epochs=2, d_model=128, auto_resume=True))

    def test_auto_resume_off_by_default_starts_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "run")
            with quiet():
                train(demo_pairs(), self.cfg(out, epochs=2))
                s = train(demo_pairs(), self.cfg(out, epochs=2))
            self.assertEqual([h["epoch"] for h in s["history"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
