"""Sanity-check a REAL ESM-2 checkpoint with molgen's embedding code. Run once on the cluster
before any long job (the unit tests use a tiny random model, so they cannot check this).

    python experiments/check_esm.py --esm-model $HOME/models/esm2_150M [--device cuda]

Checks: (1) molgen's built-in tokenisation equals the official Hugging Face tokenizer, (2) the
embeddings are finite with the expected shape, (3) an embedding does not change when the protein
is batched with a longer one (padding handled correctly; exact in float32, near-parallel in bf16), (4) different proteins get clearly
different embeddings. Exits non-zero if a check fails.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molgen.protein_encoder import EsmEmbedder, esm_token_ids  # noqa: E402

# two real human kinase fragments (SRC and ABL1 kinase-domain starts) and one longer sequence
SEQS = {
    "SRC": "VTTFVALYDYESRTETDLSFKKGERLQIVNNTEGDWWLAHSLSTGQTGYIPSNYVAPSDSIQAEEWYFGKITRRESERLLLNAENPRGTFLVRESETTKGAYCLSVSDFDNAKGLNVKHYKIRKLDSGGFYITSRTQFNSLQQLVAYYSKHADGLCHRLTTVCP",
    "ABL1": "SPNYDKWEMERTDITMKHKLGGGQYGEVYEGVWKKYSLTVAVKTLKEDTMEVEEFLKEAAVMKEIKHPNLVQLLGVCTREPPFYIITEFMTYGNLLDYLRECNRQEVNAVVLLYMATQISSAMEYLEKKNFIHRDLAARNCLVGENHLVKVADFGLSRLMTGDTYTAHAGAKFPIKWTAPESLAYNKFSIKSDVWAFGVLLWEIATYGMSPYPGIDLSQVYELLEKDYRMERPEGCPEKVYELMRACWQWNPSDRPSFAEIHQAFETMFQESSISDEVEKEL",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esm-model", required=True, help="Hugging Face id or local directory")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    ok = True

    emb = EsmEmbedder(args.esm_model, args.device)
    print(f"loaded {args.esm_model}: hidden size {emb.hidden}, device {emb.device}")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.esm_model)
        same = all(tok(s)["input_ids"] == esm_token_ids(s) for s in SEQS.values())
        print(f"[{'ok' if same else 'FAIL'}] built-in tokenisation equals the official tokenizer")
        ok &= same
    except Exception as e:  # tokenizer files not available locally
        print(f"[skip] official tokenizer not available ({type(e).__name__}); "
              "download_esm.py saves it next to the model")

    t0 = time.time()
    out = emb.embed(SEQS.values(), batch_size=2)
    print(f"embedded {len(out)} proteins in {time.time() - t0:.1f}s")
    shape_ok = all(out[s].shape == (len(s), emb.hidden) for s in SEQS.values())
    finite_ok = all(torch.isfinite(v.float()).all() for v in out.values())
    print(f"[{'ok' if shape_ok else 'FAIL'}] shapes are (n_residues, {emb.hidden})")
    print(f"[{'ok' if finite_ok else 'FAIL'}] values are finite (float16 storage did not overflow)")
    ok &= shape_ok and finite_ok

    # Padding check. The test is done in full float32 (autocast off), where padding must change
    # nothing (< 1e-3). With bf16 autocast on a GPU, rounding alone moves values by ~1e-2..1e-1
    # (bf16 keeps ~3 digits and ESM-2 has some large activations), so there we only require that
    # every residue vector stays almost parallel (cosine > 0.999); a padding bug would break that.
    short = SEQS["SRC"]
    emb32 = EsmEmbedder(args.esm_model, args.device, autocast=False)
    alone = emb32.embed([short])[short].float()
    batched = emb32.embed(list(SEQS.values()), batch_size=2)[short].float()
    diff = float((alone - batched).abs().max())
    pad_ok = diff < 1e-3
    print(f"[{'ok' if pad_ok else 'FAIL'}] float32: batching with a longer protein changes the embedding by {diff:.2e}")
    ok &= pad_ok
    if emb.autocast:
        alone_a = emb.embed([short])[short].float()
        batched_a = emb.embed(list(SEQS.values()), batch_size=2)[short].float()
        cos_min = float(torch.nn.functional.cosine_similarity(alone_a, batched_a, dim=1).min())
        amp_ok = cos_min > 0.999
        print(f"[{'ok' if amp_ok else 'FAIL'}] bf16 autocast: lowest per-residue cosine alone vs batched = {cos_min:.5f} "
              f"(max abs difference {float((alone_a - batched_a).abs().max()):.4f} is rounding noise)")
        ok &= amp_ok

    a, b = (out[s].float().mean(0) for s in SEQS.values())
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    print(f"[info] cosine similarity of the mean embeddings of SRC and ABL1: {cos:.3f} "
          "(different proteins should not be identical, but related kinases are similar)")
    ok &= cos < 0.9999

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
