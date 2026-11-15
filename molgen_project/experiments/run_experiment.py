
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from molgen.chem import canonical_smiles, clean_smiles, generation_metrics, mol_from_smiles  # noqa: E402
from molgen.data import Pair, build_smiles_vocab, clean_pairs, read_smiles_only  # noqa: E402
from molgen.generate import load_checkpoint, sample_smiles  # noqa: E402
from molgen.merge import split_by_protein  # noqa: E402
from molgen.train import TrainConfig, train  # noqa: E402

FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smiles):
    return FPGEN.GetFingerprint(mol_from_smiles(smiles))


def read_pairs(path):
    df = pd.read_csv(path, dtype=str).dropna(subset=["sequence", "smiles"])
    if "protein_name" not in df.columns:
        df["protein_name"] = ""
    df["protein_name"] = df["protein_name"].fillna("")
    return df


def score_set(generated, binders_fp, binder_set):
    uniq = sorted({c for c in map(canonical_smiles, generated) if c})
    if not uniq:
        return dict(n_unique_valid=0, mean_max_tanimoto=0.0, recovery=0.0)
    sims = [max(DataStructs.BulkTanimotoSimilarity(fp(s), binders_fp)) for s in uniq]
    return dict(
        n_unique_valid=len(uniq),
        mean_max_tanimoto=float(np.mean(sims)),
        recovery=len(set(uniq) & binder_set) / len(binder_set),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="single pairs file; split by protein here")
    ap.add_argument("--train-csv", help="pairs_train.csv from molgen.merge")
    ap.add_argument("--test-csv", help="pairs_test.csv from molgen.merge")
    ap.add_argument("--out", default="runs/kinase")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--keep-test-ligands", action="store_true",
                    help="do not remove held-out proteins' ligands from training data (--csv only)")
    # stage 2 / single-stage training
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-pairs", type=int, default=0, help="cap on training pairs (0 = all)")
    ap.add_argument("--max-src-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--protein-dropout", type=float, default=0.0)
    # stage 1
    ap.add_argument("--pretrain-smiles", help="SMILES-only file; enables the staged pipeline")
    ap.add_argument("--pretrain-max", type=int, default=0, help="cap on pre-training molecules (0 = all)")
    ap.add_argument("--pretrain-epochs", type=int, default=5)
    ap.add_argument("--pretrain-batch-size", type=int, default=128)
    ap.add_argument("--pretrain-lr", type=float, default=1e-3)
    # evaluation
    ap.add_argument("--n-eval-proteins", type=int, default=10)
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if not (args.csv or (args.train_csv and args.test_csv)):
        ap.error("provide --csv, or both --train-csv and --test-csv")
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "run_config.json"), "w"), indent=2)

    # ------------------------------------------------------------------------- data
    if args.csv:
        df = read_pairs(args.csv)
        train_df, test_df = split_by_protein(df, args.test_frac, args.seed, group_by_name=True)
    else:
        train_df, test_df = read_pairs(args.train_csv), read_pairs(args.test_csv)
    test_smiles = {c for c in map(clean_smiles, test_df["smiles"]) if c}
    if args.csv and not args.keep_test_ligands:
        keep = ~train_df["smiles"].map(lambda s: clean_smiles(s) in test_smiles)
        print(f"removed {int((~keep).sum())} training pairs whose ligand also binds a held-out protein")
        train_df = train_df[keep].reset_index(drop=True)
    print(f"pairs: train={len(train_df)} test={len(test_df)} | proteins: "
          f"train={train_df['sequence'].nunique()} test={test_df['sequence'].nunique()}")

    pairs = [Pair(s, m) for s, m in zip(train_df["sequence"], train_df["smiles"])]
    if args.max_pairs and len(pairs) > args.max_pairs:
        random.Random(args.seed).shuffle(pairs)
        pairs = pairs[: args.max_pairs]
        print(f"subsampled training pairs to {len(pairs)}")

    pre_set = set()
    ckpt = os.path.join(args.out, "best.pt")
    common = dict(d_model=args.d_model, nhead=4, num_layers=args.num_layers,
                  dim_feedforward=args.d_model * 4, max_src_len=args.max_src_len, max_tgt_len=128,
                  seed=args.seed, log_every=1)

    if not args.skip_train:
        resume_from, vocab = None, None
        if args.pretrain_smiles:
            raw = read_smiles_only(args.pretrain_smiles, args.pretrain_max or None)
            pre_pairs = clean_pairs(raw + [Pair("", p.smiles) for p in pairs], max_smiles_tokens=126)
            pre_pairs = [p for p in pre_pairs if p.smiles not in test_smiles]
            pre_set = {p.smiles for p in pre_pairs}
            vocab = build_smiles_vocab(clean_pairs(pre_pairs + pairs + [Pair("", s) for s in test_smiles],
                                                   max_smiles_tokens=126))
            print(f"stage 1: unconditional pre-training on {len(pre_pairs)} molecules, vocab {len(vocab)}")
            cfg1 = TrainConfig(out_dir=os.path.join(args.out, "pretrain"), epochs=args.pretrain_epochs,
                               batch_size=args.pretrain_batch_size, lr=args.pretrain_lr,
                               val_frac=0.02, warmup_steps=200, **common)
            s1 = train(pre_pairs, cfg1, vocab=vocab)
            print(f"stage 1 done in {s1['seconds']:.0f}s, best loss {s1['best_loss']:.4f}")
            resume_from = s1["checkpoint"]
        cfg2 = TrainConfig(out_dir=args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                           dropout=0.1, warmup_steps=200, resume_from=resume_from,
                           protein_dropout=args.protein_dropout, val_by_protein=True, **common)
        s2 = train(pairs, cfg2, vocab=vocab if resume_from is None else None)
        print(f"training done in {s2['seconds']:.0f}s, best loss {s2['best_loss']:.4f}")
    elif args.pretrain_smiles and os.path.exists(os.path.join(args.out, "pretrain", "train_smiles.txt")):
        pre_set = {l.strip() for l in open(os.path.join(args.out, "pretrain", "train_smiles.txt")) if l.strip()}

    # ------------------------------------------------------------------ evaluation
    model, pv, sv = load_checkpoint(ckpt, "cpu")
    train_set = {l.strip() for l in open(os.path.join(args.out, "train_smiles.txt")) if l.strip()} | pre_set
    train_list = sorted(train_set)

    eval_prots = []
    for seq, g in test_df.groupby("sequence"):
        binders = sorted({c for c in map(clean_smiles, g["smiles"]) if c})
        if len(binders) >= 20:
            name = g["protein_name"].iloc[0] or f"protein_{len(eval_prots)}"
            eval_prots.append((name, seq, binders))
    random.Random(args.seed).shuffle(eval_prots)
    eval_prots = eval_prots[: args.n_eval_proteins]
    if not eval_prots:
        raise SystemExit("no held-out protein has >= 20 known binders; lower the threshold or enlarge the data")
    print(f"evaluating on {len(eval_prots)} held-out proteins")

    generated = {}
    for name, seq, _ in eval_prots:
        generated[name] = sample_smiles(model, pv, sv, seq, args.n_samples,
                                        temperature=args.temperature, top_k=args.top_k,
                                        batch_size=100, seed=args.seed)
    rng = random.Random(args.seed + 1)
    rows = []
    for i, (name, seq, binders) in enumerate(eval_prots):
        bfp = [fp(b) for b in binders]
        bset = set(binders)
        other = eval_prots[(i + 1) % len(eval_prots)][0]
        rand = rng.sample(train_list, min(args.n_samples, len(train_list)))
        m = generation_metrics(generated[name], train_set)
        own = score_set(generated[name], bfp, bset)
        wrong = score_set(generated[other], bfp, bset)
        rnd = score_set(rand, bfp, bset)
        rows.append(dict(protein=name, n_binders=len(binders),
                         validity=m["validity"], uniqueness=m["uniqueness"], novelty=m["novelty"],
                         drug_like=m["drug_like"], mean_qed=m["mean_qed"],
                         own_tanimoto=own["mean_max_tanimoto"], wrong_tanimoto=wrong["mean_max_tanimoto"],
                         random_tanimoto=rnd["mean_max_tanimoto"],
                         own_recovery=own["recovery"], wrong_recovery=wrong["recovery"],
                         random_recovery=rnd["recovery"]))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "eval_per_protein.csv"), index=False)
    summ = res.drop(columns=["protein"]).mean().round(4).to_dict()
    summ["n_eval_proteins"] = len(res)
    json.dump(summ, open(os.path.join(args.out, "eval_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
