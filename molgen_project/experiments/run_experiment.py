"""Train molgen on real protein-ligand pairs and evaluate on HELD-OUT proteins.

Two ways to supply data:
  --csv FILE                 one pairs file (columns: sequence, smiles[, protein_name]); the
                             protein-level split is done here (see molgen.merge.split_by_protein)
  --train-csv A --test-csv B files produced by `python -m molgen.merge` (already split)

Optional staged training (recommended): --pretrain-smiles FILE runs stage 1 (unconditional
pre-training on SMILES-only data, empty protein) before stage 2 (fine-tuning on the pairs,
starting from the stage-1 weights, with protein dropout).

Leakage control: unless --keep-test-ligands is given, every ligand of a held-out protein is
removed from the training pairs and from the pre-training set, so recovering a known binder
means the model generated it, not recalled it.

Controls, for every held-out protein P with known binders B(P):
  own     : molecules generated for P, scored against B(P)
  wrong   : molecules generated for a DIFFERENT held-out protein Q, scored against B(P)
  random  : randomly drawn training molecules, scored against B(P)
If conditioning on the protein helps, own > wrong. Tanimoto = max Morgan(r=2, 2048) similarity
to any known binder; recovery = fraction of B(P) regenerated exactly. Held-out proteins can
still be paralogs of training proteins, so this is a held-out-protein test, not held-out-family.
"""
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
from molgen.baselines import ligands_by_protein, neighbor_samples, shuffle_protein_assignment  # noqa: E402
from molgen.chem import canonical_smiles, clean_smiles, generation_metrics, mol_from_smiles  # noqa: E402
from molgen.data import Pair, build_smiles_vocab, clean_pairs, read_smiles_only  # noqa: E402
from molgen.diagnostics import conditioning_losses  # noqa: E402
from molgen.protein_encoder import DEFAULT_ESM  # noqa: E402
from molgen.generate import load_checkpoint, sample_smiles  # noqa: E402
from molgen.merge import cap_per_protein, load_clusters, split_by_protein  # noqa: E402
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
    ap.add_argument("--max-per-protein", type=int, default=0,
                    help="cap on training pairs per protein, so ligand-rich proteins do not dominate (0 = none)")
    ap.add_argument("--cluster-file", help="CSV (sequence, cluster): whole protein clusters go to train or "
                                           "test (with --csv). See experiments/make_protein_clusters.py")
    ap.add_argument("--max-src-len", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2, help="decoder layers")
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--protein-dropout", type=float, default=0.0)
    ap.add_argument("--shuffle-proteins", action="store_true",
                    help="CONTROL run: randomly permute which protein each training ligand is paired with "
                         "(see molgen/baselines.py). A model that cannot learn the protein-ligand relationship "
                         "scores like this on held-out proteins")
    ap.add_argument("--smiles-augment", type=float, default=0.0,
                    help="probability of a random SMILES spelling per training example (stage 1 and 2)")
    # protein encoder and compute (see hpc/README.md)
    ap.add_argument("--encoder", choices=["scratch", "esm"], default="scratch")
    ap.add_argument("--esm-model", default=DEFAULT_ESM, help="Hugging Face id or local directory")
    ap.add_argument("--esm-cache", help="protein embedding cache file (built if missing)")
    ap.add_argument("--esm-adapter-layers", type=int, default=0,
                    help="optional trainable Transformer layers over the ESM-2 features (0 = none)")
    ap.add_argument("--esm-max-residues", type=int, default=1022)
    ap.add_argument("--esm-batch-size", type=int, default=8)
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--auto-resume", action="store_true", help="continue each stage from its last.pt")
    ap.add_argument("--cond-pairs", type=int, default=600, help="pairs used by the protein-use diagnostic")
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
        clusters = load_clusters(args.cluster_file) if args.cluster_file else None
        train_df, test_df = split_by_protein(df, args.test_frac, args.seed, group_by_name=True, clusters=clusters)
    else:
        train_df, test_df = read_pairs(args.train_csv), read_pairs(args.test_csv)
    test_smiles = {c for c in map(clean_smiles, test_df["smiles"]) if c}
    if args.csv and not args.keep_test_ligands:
        keep = ~train_df["smiles"].map(lambda s: clean_smiles(s) in test_smiles)
        print(f"removed {int((~keep).sum())} training pairs whose ligand also binds a held-out protein")
        train_df = train_df[keep].reset_index(drop=True)
    print(f"pairs: train={len(train_df)} test={len(test_df)} | proteins: "
          f"train={train_df['sequence'].nunique()} test={test_df['sequence'].nunique()}")

    if args.max_per_protein:
        n0 = len(train_df)
        train_df = cap_per_protein(train_df, args.max_per_protein, args.seed)
        print(f"capped training pairs at {args.max_per_protein} per protein: {n0} -> {len(train_df)}")
    pairs = [Pair(s, m) for s, m in zip(train_df["sequence"], train_df["smiles"])]
    if args.max_pairs and len(pairs) > args.max_pairs:
        random.Random(args.seed).shuffle(pairs)
        pairs = pairs[: args.max_pairs]
        print(f"subsampled training pairs to {len(pairs)}")

    true_pairs = list(pairs)  # real assignment, kept for the neighbour baseline
    if args.shuffle_proteins:
        pairs = shuffle_protein_assignment(pairs, random.Random(args.seed + 2))
        print("CONTROL RUN: protein-ligand assignment of the training pairs was shuffled")

    pre_set = set()
    ckpt = os.path.join(args.out, "best.pt")
    common = dict(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
                  dim_feedforward=args.d_model * 4, max_src_len=args.max_src_len, max_tgt_len=128,
                  seed=args.seed, log_every=1, device=args.device, encoder=args.encoder,
                  smiles_augment=args.smiles_augment,
                  esm_model=args.esm_model, esm_cache=args.esm_cache,
                  esm_adapter_layers=args.esm_adapter_layers, esm_max_residues=args.esm_max_residues,
                  esm_batch_size=args.esm_batch_size, amp=args.amp, grad_accum=args.grad_accum,
                  num_workers=args.num_workers, auto_resume=args.auto_resume)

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
    eval_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, pv, sv = load_checkpoint(ckpt, eval_device)
    train_set = {l.strip() for l in open(os.path.join(args.out, "train_smiles.txt")) if l.strip()} | pre_set
    train_list = sorted(train_set)

    eval_prots, used_names = [] , {}
    for seq, g in test_df.groupby("sequence"):
        binders = sorted({c for c in map(clean_smiles, g["smiles"]) if c})
        if len(binders) >= 20:
            base = g["protein_name"].iloc[0] or f"protein_{len(eval_prots)}"
            # results are keyed by name: different sequences sharing a name (orthologs, mutants) must not collide
            used_names[base] = used_names.get(base, 0) + 1
            name = base if used_names[base] == 1 else f"{base}_{used_names[base]}"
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
                                        batch_size=100, seed=args.seed,
                                        esm_model=args.esm_model if args.encoder == "esm" else None,
                                        esm_cache_path=args.esm_cache)
    # baselines (see molgen/baselines.py): the same model with no protein, and the neighbour copy
    esm_kw = dict(esm_model=args.esm_model if args.encoder == "esm" else None, esm_cache_path=args.esm_cache)
    empty = {name: sample_smiles(model, pv, sv, "", args.n_samples, temperature=args.temperature,
                                 top_k=args.top_k, batch_size=100, seed=args.seed, **esm_kw)
             for name, _, _ in eval_prots}
    train_by_protein = ligands_by_protein(true_pairs)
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
        emp = score_set(empty[name], bfp, bset)
        nb_smiles, nb_sim = neighbor_samples(seq, train_by_protein, args.n_samples, rng)
        nb = score_set(nb_smiles, bfp, bset)
        rows.append(dict(protein=name, n_binders=len(binders),
                         validity=m["validity"], uniqueness=m["uniqueness"], novelty=m["novelty"],
                         drug_like=m["drug_like"], mean_qed=m["mean_qed"],
                         own_tanimoto=own["mean_max_tanimoto"], wrong_tanimoto=wrong["mean_max_tanimoto"],
                         random_tanimoto=rnd["mean_max_tanimoto"],
                         own_recovery=own["recovery"], wrong_recovery=wrong["recovery"],
                         random_recovery=rnd["recovery"],
                         empty_tanimoto=emp["mean_max_tanimoto"], empty_recovery=emp["recovery"],
                         neighbor_tanimoto=nb["mean_max_tanimoto"], neighbor_recovery=nb["recovery"],
                         neighbor_similarity=nb_sim))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "eval_per_protein.csv"), index=False)
    summ = res.drop(columns=["protein"]).mean().round(4).to_dict()
    summ["n_eval_proteins"] = len(res)
    # model vs its controls: positive = the protein-conditioned molecules are closer to the real binders
    summ["own_minus_wrong"] = round(float((res["own_tanimoto"] - res["wrong_tanimoto"]).mean()), 4)
    summ["own_minus_empty"] = round(float((res["own_tanimoto"] - res["empty_tanimoto"]).mean()), 4)
    summ["own_minus_neighbor"] = round(float((res["own_tanimoto"] - res["neighbor_tanimoto"]).mean()), 4)
    summ["proteins_own_gt_wrong"] = int((res["own_tanimoto"] > res["wrong_tanimoto"]).sum())
    summ["proteins_own_gt_empty"] = int((res["own_tanimoto"] > res["empty_tanimoto"]).sum())
    summ["shuffled_control"] = bool(args.shuffle_proteins)

    # Does the model use the protein? Loss on the true SMILES with the own / a wrong / no protein.
    # gap = wrong - own; a gap clearly above 0.05 means the protein changes the model's predictions.
    cond = {}
    for label, source in (("heldout", [Pair(sq, m) for sq, m in zip(test_df["sequence"], test_df["smiles"])]),
                          ("train", list(pairs))):
        rng2 = random.Random(args.seed)
        rng2.shuffle(source)
        try:
            r = conditioning_losses(model, pv, sv, source[: args.cond_pairs], seed=args.seed,
                                    esm_model=args.esm_model if args.encoder == "esm" else None,
                                    esm_cache_path=args.esm_cache)
        except ValueError as e:  # e.g. fewer than 2 distinct proteins
            print(f"protein-use diagnostic ({label}) skipped: {e}")
            continue
        cond[label] = {k: round(v, 4) for k, v in r.items()}
        summ[f"cond_gap_{label}"] = cond[label]["gap"]
        print(f"protein-use diagnostic ({label}): own {r['own']:.4f} | wrong {r['wrong']:.4f} | "
              f"empty {r['empty']:.4f} | gap {r['gap']:.4f}")
    json.dump(cond, open(os.path.join(args.out, "conditioning_check.json"), "w"), indent=2)
    json.dump(summ, open(os.path.join(args.out, "eval_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
