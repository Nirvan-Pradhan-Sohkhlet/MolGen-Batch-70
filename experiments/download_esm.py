"""Download an ESM-2 checkpoint to a local directory (run on a machine WITH internet, e.g. the
cluster's login node), so that offline GPU nodes can load it with --esm-model <directory>.

    python experiments/download_esm.py --model facebook/esm2_t30_150M_UR50D --out $HOME/models/esm2_150M

Sizes: esm2_t6_8M ~30 MB, esm2_t12_35M ~140 MB, esm2_t30_150M ~600 MB, esm2_t33_650M ~2.6 GB,
esm2_t36_3B ~11 GB. Hidden sizes: 320 / 480 / 640 / 1280 / 2560.
"""
import argparse


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/esm2_t30_150M_UR50D")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer, EsmModel

    model = EsmModel.from_pretrained(args.model, add_pooling_layer=False)
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print(f"saved {args.model} (hidden size {model.config.hidden_size}) to {args.out}")
    print(f"use it with:  --esm-model {args.out}")


if __name__ == "__main__":
    main()
