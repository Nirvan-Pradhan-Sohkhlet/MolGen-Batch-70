"""Training script: a single run, or a staged pre-train -> fine-tune pipeline.

Examples
--------
Smoke test on the built-in synthetic demo data::

    python -m molgen.train --demo --epochs 100 --out runs/demo

Single-stage on real data (column names depend on your export)::

    python -m molgen.train --data bindingdb.tsv --sep $'\\t' \\
        --protein-col "BindingDB Target Chain Sequence" --smiles-col "Ligand SMILES" \\
        --out runs/bindingdb

ESM-2 protein encoder (frozen ESM-2 embeddings instead of the from-scratch encoder; add
``--encoder esm --esm-model facebook/esm2_t30_150M_UR50D --esm-cache data/esm_cache.pt`` to any of
the commands below; see hpc/README.md for cluster use).

Recommended staged pipeline (see README): build merged files first with
``python -m molgen.merge`` (gives smiles_pretrain.smi, pairs_train.csv, smiles_vocab.json), then::

    # stage 1: learn SMILES syntax/chemistry with no protein (empty-protein examples)
    python -m molgen.train --smiles-file data/merged/smiles_pretrain.smi \\
        --vocab data/merged/smiles_vocab.json --max-src-len 512 --epochs 10 --out runs/pretrain

    # stage 2: learn protein conditioning, starting from the stage-1 weights
    python -m molgen.train --data data/merged/pairs_train.csv \\
        --protein-col sequence --smiles-col smiles \\
        --resume-from runs/pretrain/best.pt --protein-dropout 0.15 --val-by-protein \\
        --lr 3e-4 --epochs 30 --out runs/finetune
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import (
    Pair,
    PairDataset,
    build_smiles_vocab,
    clean_pairs,
    collate,
    filter_in_vocab,
    mix_pairs,
    read_pairs_csv,
    read_smiles_only,
    split_pairs,
)
from .demo_data import demo_pairs
from .model import ModelConfig, ProteinToSmilesTransformer, count_parameters
from .protein_encoder import DEFAULT_ESM, ESM_MAX_RESIDUES, ensure_cache
from .tokenizer import PAD_ID, Vocab


@dataclass
class TrainConfig:
    out_dir: str = "runs/default"
    epochs: int = 50
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    val_frac: float = 0.1
    seed: int = 0
    max_src_len: int = 512
    max_tgt_len: int = 128
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    device: Optional[str] = None
    log_every: int = 10
    # staged training
    resume_from: Optional[str] = None          # checkpoint to continue from (fine-tuning)
    vocab_path: Optional[str] = None           # fixed SMILES vocabulary (JSON)
    protein_dropout: float = 0.0               # P(example served with an empty protein)
    max_unconditional_frac: Optional[float] = None  # cap on share of empty-protein pairs
    val_by_protein: bool = False               # keep proteins on one side of the split
    smiles_augment: float = 0.0                # probability of a random SMILES spelling per training example
    # protein encoder: "scratch" (trained from random init) or "esm" (frozen ESM-2 embeddings)
    encoder: str = "scratch"
    esm_model: str = DEFAULT_ESM               # Hugging Face id, or a local directory (offline nodes)
    esm_cache: Optional[str] = None            # .pt file of cached embeddings (built if missing)
    esm_adapter_layers: int = 0                # optional trainable Transformer layers on top of the projection (0 = none; memory grows with batch x length^2)
    esm_max_residues: int = ESM_MAX_RESIDUES   # longer proteins are truncated (ESM-2 limit: 1022)
    esm_batch_size: int = 8                    # batch size when embedding proteins with ESM-2
    # compute / cluster
    amp: str = "off"                           # "off", "bf16" or "fp16" mixed precision (CUDA only)
    grad_accum: int = 1                        # micro-batches per optimiser step
    num_workers: int = 0                       # DataLoader worker processes
    auto_resume: bool = False                  # continue from <out>/last.pt if it exists


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scheduler(optimizer, warmup: int, total_steps: int):
    warmup = max(1, warmup)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(
    model: ProteinToSmilesTransformer,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
    scheduler=None,
    grad_clip: float = 1.0,
    amp: str = "off",
    grad_accum: int = 1,
    scaler=None,
) -> float:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates.
    Returns the mean per-token cross-entropy over non-pad targets.

    amp: "bf16" / "fp16" mixed precision on CUDA ("fp16" needs a GradScaler in `scaler`).
    grad_accum: micro-batches per optimiser step; the scheduler steps once per optimiser step."""
    training = optimizer is not None
    model.train(training)
    use_amp = amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    n_batches = len(loader)
    total_loss, total_tokens = 0.0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for i, (src, tgt) in enumerate(loader):
            src, tgt = src.to(device), tgt.to(device)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(src, tgt_in)
            loss = criterion(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            if training:
                scaled = loss / grad_accum
                (scaler.scale(scaled) if scaler is not None else scaled).backward()
                if (i + 1) % grad_accum == 0 or i + 1 == n_batches:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
            n_tok = int(tgt_out.ne(PAD_ID).sum())
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
    return total_loss / max(1, total_tokens)


def save_checkpoint(path: str, model, smiles_vocab: Vocab, history: List[Dict], cfg: TrainConfig) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.cfg.to_dict(),
            "smiles_vocab": smiles_vocab.itos,
            "history": history,
            "train_config": cfg.__dict__,
        },
        path,
    )


def train(pairs: List[Pair], cfg: TrainConfig, vocab: Optional[Vocab] = None) -> Dict:
    """Clean `pairs`, train a model, write checkpoint + training set, return a summary.

    Staged use: pass `cfg.resume_from` to continue from an earlier checkpoint. The
    checkpoint's SMILES vocabulary and model dimensions are then adopted (a conflicting
    `vocab` / `cfg.vocab_path` raises), and pairs containing tokens outside that vocabulary
    are dropped with a message. For a fresh run, `vocab` / `cfg.vocab_path` fixes the
    vocabulary so a later stage can share the same token ids."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(cfg.out_dir, exist_ok=True)

    fixed_vocab = vocab
    if cfg.vocab_path:
        loaded = Vocab.load(cfg.vocab_path)
        if fixed_vocab is not None and fixed_vocab.itos != loaded.itos:
            raise ValueError("`vocab` and cfg.vocab_path describe different vocabularies")
        fixed_vocab = loaded

    resume = None
    model_cfg: Optional[ModelConfig] = None
    if cfg.resume_from:
        resume = torch.load(cfg.resume_from, map_location="cpu", weights_only=True)
        ckpt_vocab = Vocab(resume["smiles_vocab"])
        if fixed_vocab is not None and fixed_vocab.itos != ckpt_vocab.itos:
            raise ValueError(
                "The supplied vocabulary differs from the one stored in the checkpoint. "
                "Build one shared vocabulary (python -m molgen.merge) before pre-training."
            )
        fixed_vocab = ckpt_vocab
        model_cfg = ModelConfig(**resume["model_config"])
        model_cfg.dropout = cfg.dropout
        if cfg.encoder == "esm" and model_cfg.encoder_type != "esm":
            raise ValueError("--encoder esm was requested, but the checkpoint to resume from uses the "
                             "from-scratch encoder; pre-train again with --encoder esm")
        if model_cfg.encoder_type == "esm":
            model_cfg.esm_name = cfg.esm_model  # where ESM-2 lives on this machine (may be a local path)
        cfg = replace(
            cfg,
            max_src_len=model_cfg.max_src_len,
            max_tgt_len=model_cfg.max_tgt_len,
            d_model=model_cfg.d_model,
            nhead=model_cfg.nhead,
            num_layers=model_cfg.num_decoder_layers,
            dim_feedforward=model_cfg.dim_feedforward,
            encoder=model_cfg.encoder_type,
            esm_adapter_layers=model_cfg.num_encoder_layers if model_cfg.encoder_type == "esm" else cfg.esm_adapter_layers,
        )
        print(f"resuming from {cfg.resume_from} (model dimensions and vocabulary taken from it)")

    # SMILES need <bos> + <eos>, hence max_tgt_len - 2 tokens of body.
    pairs = clean_pairs(pairs, max_smiles_tokens=cfg.max_tgt_len - 2)
    smiles_vocab = fixed_vocab if fixed_vocab is not None else build_smiles_vocab(pairs)
    if fixed_vocab is not None:
        pairs, n_oov = filter_in_vocab(pairs, fixed_vocab)
        if n_oov:
            print(f"dropped {n_oov} pairs with tokens outside the fixed vocabulary")
    pairs = mix_pairs(pairs, cfg.max_unconditional_frac, cfg.seed)
    if len(pairs) < 2:
        raise ValueError(f"Only {len(pairs)} valid pairs after cleaning; need at least 2")
    train_pairs, val_pairs = split_pairs(pairs, cfg.val_frac, cfg.seed, cfg.val_by_protein)

    if cfg.encoder not in ("scratch", "esm"):
        raise ValueError(f"encoder must be 'scratch' or 'esm', got {cfg.encoder!r}")
    if cfg.amp not in ("off", "bf16", "fp16"):
        raise ValueError(f"amp must be 'off', 'bf16' or 'fp16', got {cfg.amp!r}")
    if cfg.grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")

    protein_vocab = Vocab.protein()
    protein_cache = None
    if cfg.encoder == "esm":
        # ESM-2 runs once per distinct protein here (and only if the cache file lacks it); training
        # itself never touches ESM-2, so the cache can also be built on another machine beforehand.
        protein_cache = ensure_cache(
            cfg.esm_model, {p.protein for p in pairs if p.protein}, cfg.esm_cache, cfg.device,
            cfg.esm_max_residues, cfg.esm_batch_size,
        )
        if model_cfg is not None and model_cfg.esm_dim != protein_cache.hidden:
            raise ValueError(f"ESM-2 model {cfg.esm_model!r} has hidden size {protein_cache.hidden}, but the "
                             f"checkpoint was trained with hidden size {model_cfg.esm_dim}")
    train_ds = PairDataset(
        train_pairs, protein_vocab, smiles_vocab, cfg.max_src_len, cfg.max_tgt_len,
        protein_dropout=cfg.protein_dropout, seed=cfg.seed, protein_cache=protein_cache,
        augment_smiles=cfg.smiles_augment,
    )
    val_ds = (
        PairDataset(val_pairs, protein_vocab, smiles_vocab, cfg.max_src_len, cfg.max_tgt_len,
                    protein_cache=protein_cache)
        if val_pairs else None
    )
    loader_kw = dict(collate_fn=collate, num_workers=cfg.num_workers,
                     pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, **loader_kw)
    val_loader = (
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **loader_kw)
        if val_ds is not None else None
    )

    if model_cfg is None:
        esm = cfg.encoder == "esm"
        model_cfg = ModelConfig(
            src_vocab_size=len(protein_vocab),
            tgt_vocab_size=len(smiles_vocab),
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_encoder_layers=cfg.esm_adapter_layers if esm else cfg.num_layers,
            num_decoder_layers=cfg.num_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            max_src_len=cfg.esm_max_residues if esm else cfg.max_src_len,
            max_tgt_len=cfg.max_tgt_len,
            encoder_type=cfg.encoder,
            esm_name=cfg.esm_model if esm else "",
            esm_dim=protein_cache.hidden if esm else 0,
        )
    model = ProteinToSmilesTransformer(model_cfg)
    if resume is not None:
        model.load_state_dict(resume["model_state"])
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.weight_decay
    )
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, min(cfg.warmup_steps, max(1, total_steps // 10)), total_steps)
    scaler = torch.amp.GradScaler("cuda") if (cfg.amp == "fp16" and device.type == "cuda") else None

    n_uncond = sum(1 for p in train_pairs if not p.protein)
    print(
        f"device={device}  params={count_parameters(model):,}  "
        f"train={len(train_ds)} ({n_uncond} unconditional)  val={len(val_ds) if val_ds else 0}  "
        f"smiles_vocab={len(smiles_vocab)}  encoder={model_cfg.encoder_type}"
        + (f" ({model_cfg.esm_name}, dim {model_cfg.esm_dim})" if model_cfg.encoder_type == "esm" else "")
        + f"  amp={cfg.amp}  grad_accum={cfg.grad_accum}"
    )

    ckpt_path = os.path.join(cfg.out_dir, "best.pt")
    last_path = os.path.join(cfg.out_dir, "last.pt")
    history: List[Dict] = []
    best = float("inf")
    start_epoch = 1
    if cfg.auto_resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["model_config"] != model_cfg.to_dict():
            raise ValueError(f"{last_path} was written by a run with a different model configuration; "
                             "use a fresh --out directory or delete it")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"] + 1
        print(f"auto-resume: continuing after epoch {state['epoch']} from {last_path}")
    start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, cfg.grad_clip,
                       amp=cfg.amp, grad_accum=cfg.grad_accum, scaler=scaler)
        va = run_epoch(model, val_loader, criterion, device, amp=cfg.amp) if val_loader else None
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        monitored = va if va is not None else tr
        if monitored < best:
            best = monitored
            save_checkpoint(ckpt_path, model, smiles_vocab, history, cfg)
        # full training state after every epoch, so a job killed at its wall-time limit can resume
        torch.save({
            "model_state": model.state_dict(), "model_config": model_cfg.to_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch, "best": best, "history": history,
        }, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        if epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs:
            msg = f"epoch {epoch:4d}  train_loss {tr:.4f}"
            if va is not None:
                msg += f"  val_loss {va:.4f}"
            print(msg)

    # Final history (best.pt holds the history up to its own epoch)
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    # The training set is stored so generation can report novelty.
    with open(os.path.join(cfg.out_dir, "train_smiles.txt"), "w") as fh:
        fh.write("\n".join(sorted({p.smiles for p in train_pairs})) + "\n")

    return {
        "checkpoint": ckpt_path,
        "best_loss": best,
        "n_train": len(train_ds),
        "n_val": len(val_ds) if val_ds else 0,
        "seconds": time.time() - start,
        "history": history,
    }


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the protein -> SMILES generator")
    src = p.add_argument_group("data")
    src.add_argument("--demo", action="store_true", help="use the built-in SYNTHETIC demo data")
    src.add_argument("--data", help="delimited file with protein + SMILES columns")
    src.add_argument("--sep", default=",", help="delimiter of --data (use $'\\t' for TSV)")
    src.add_argument("--protein-col", help="protein sequence column name in --data")
    src.add_argument("--smiles-col", help="SMILES column name in --data")
    src.add_argument("--smiles-file", help="SMILES-only file for unconditional training (e.g. ZINC)")
    src.add_argument("--limit", type=int, help="max rows to read from each file")
    d = TrainConfig()
    st = p.add_argument_group("staged training")
    st.add_argument("--resume-from", help="checkpoint to continue from (fine-tuning stage)")
    st.add_argument("--vocab", help="fixed SMILES vocabulary JSON (from python -m molgen.merge)")
    st.add_argument("--protein-dropout", type=float, default=d.protein_dropout,
                    help="probability a training example is served with an empty protein")
    st.add_argument("--max-unconditional-frac", type=float, default=None,
                    help="cap the share of empty-protein pairs in [0, 1)")
    st.add_argument("--smiles-augment", type=float, default=d.smiles_augment,
                    help="probability (0-1) that a training SMILES is shown as a random spelling of the "
                         "molecule; 0 disables (default). Treat as an ablation: it did not raise validity "
                         "in a small CPU test (see README)")
    st.add_argument("--val-by-protein", action="store_true",
                    help="keep each protein entirely in train or validation")
    en = p.add_argument_group("protein encoder (ESM-2)")
    en.add_argument("--encoder", choices=["scratch", "esm"], default=d.encoder,
                    help="scratch: trained from random init; esm: frozen ESM-2 embeddings")
    en.add_argument("--esm-model", default=d.esm_model,
                    help="Hugging Face id or local directory of an ESM-2 checkpoint")
    en.add_argument("--esm-cache", default=d.esm_cache,
                    help="file of cached protein embeddings (loaded if present, otherwise built and saved)")
    en.add_argument("--esm-adapter-layers", type=int, default=d.esm_adapter_layers,
                    help="trainable Transformer layers on top of the ESM-2 projection (0 = none)")
    en.add_argument("--esm-max-residues", type=int, default=d.esm_max_residues,
                    help="proteins longer than this are truncated (ESM-2 limit 1022)")
    en.add_argument("--esm-batch-size", type=int, default=d.esm_batch_size)
    hp = p.add_argument_group("compute / cluster")
    hp.add_argument("--amp", choices=["off", "bf16", "fp16"], default=d.amp,
                    help="mixed precision on CUDA (bf16 on A100/H100, fp16 on older GPUs)")
    hp.add_argument("--grad-accum", type=int, default=d.grad_accum,
                    help="micro-batches per optimiser step (effective batch = batch-size x this)")
    hp.add_argument("--num-workers", type=int, default=d.num_workers, help="DataLoader worker processes")
    hp.add_argument("--auto-resume", action="store_true",
                    help="continue from <out>/last.pt if it exists (use with a requeueing job)")
    p.add_argument("--out", default=d.out_dir)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device)
    p.add_argument("--max-src-len", type=int, default=d.max_src_len)
    p.add_argument("--max-tgt-len", type=int, default=d.max_tgt_len)
    p.add_argument("--d-model", type=int, default=d.d_model)
    p.add_argument("--nhead", type=int, default=d.nhead)
    p.add_argument("--num-layers", type=int, default=d.num_layers,
                   help="decoder layers (also the encoder layers of the from-scratch encoder)")
    p.add_argument("--dim-feedforward", type=int, default=d.dim_feedforward)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--val-frac", type=float, default=d.val_frac)
    args = p.parse_args(argv)

    if not (args.demo or args.data or args.smiles_file):
        p.error("provide --demo, --data (with --protein-col/--smiles-col) and/or --smiles-file")
    if args.data and not (args.protein_col and args.smiles_col):
        p.error("--data requires --protein-col and --smiles-col")
    if not 0.0 <= args.protein_dropout <= 1.0:
        p.error("--protein-dropout must be in [0, 1]")
    if args.max_unconditional_frac is not None and not 0.0 <= args.max_unconditional_frac < 1.0:
        p.error("--max-unconditional-frac must be in [0, 1)")
    if args.grad_accum < 1:
        p.error("--grad-accum must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    pairs: List[Pair] = []
    if args.demo:
        pairs += demo_pairs()
    if args.data:
        pairs += read_pairs_csv(args.data, args.protein_col, args.smiles_col, args.sep, args.limit)
    if args.smiles_file:
        pairs += read_smiles_only(args.smiles_file, args.limit)

    cfg = TrainConfig(
        out_dir=args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device=args.device, max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len, d_model=args.d_model, nhead=args.nhead,
        num_layers=args.num_layers, dim_feedforward=args.dim_feedforward,
        dropout=args.dropout, label_smoothing=args.label_smoothing, val_frac=args.val_frac,
        resume_from=args.resume_from, vocab_path=args.vocab,
        protein_dropout=args.protein_dropout,
        max_unconditional_frac=args.max_unconditional_frac,
        val_by_protein=args.val_by_protein, smiles_augment=args.smiles_augment,
        encoder=args.encoder, esm_model=args.esm_model, esm_cache=args.esm_cache,
        esm_adapter_layers=args.esm_adapter_layers, esm_max_residues=args.esm_max_residues,
        esm_batch_size=args.esm_batch_size, amp=args.amp, grad_accum=args.grad_accum,
        num_workers=args.num_workers, auto_resume=args.auto_resume,
    )
    summary = train(pairs, cfg)
    print(f"best loss {summary['best_loss']:.4f}  checkpoint: {summary['checkpoint']}")


if __name__ == "__main__":
    main()
