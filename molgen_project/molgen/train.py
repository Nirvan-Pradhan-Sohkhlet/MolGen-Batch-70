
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
) -> float:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates.
    Returns the mean per-token cross-entropy over non-pad targets."""
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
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
        cfg = replace(
            cfg,
            max_src_len=model_cfg.max_src_len,
            max_tgt_len=model_cfg.max_tgt_len,
            d_model=model_cfg.d_model,
            nhead=model_cfg.nhead,
            num_layers=model_cfg.num_encoder_layers,
            dim_feedforward=model_cfg.dim_feedforward,
        )
        print(f"resuming from {cfg.resume_from} (model dimensions and vocabulary taken from it)")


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

    protein_vocab = Vocab.protein()
    train_ds = PairDataset(
        train_pairs, protein_vocab, smiles_vocab, cfg.max_src_len, cfg.max_tgt_len,
        protein_dropout=cfg.protein_dropout, seed=cfg.seed,
    )
    val_ds = (
        PairDataset(val_pairs, protein_vocab, smiles_vocab, cfg.max_src_len, cfg.max_tgt_len)
        if val_pairs else None
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = (
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)
        if val_ds is not None else None
    )

    if model_cfg is None:
        model_cfg = ModelConfig(
            src_vocab_size=len(protein_vocab),
            tgt_vocab_size=len(smiles_vocab),
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_encoder_layers=cfg.num_layers,
            num_decoder_layers=cfg.num_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            max_src_len=cfg.max_src_len,
            max_tgt_len=cfg.max_tgt_len,
        )
    model = ProteinToSmilesTransformer(model_cfg)
    if resume is not None:
        model.load_state_dict(resume["model_state"])
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.weight_decay
    )
    total_steps = cfg.epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, min(cfg.warmup_steps, max(1, total_steps // 10)), total_steps)

    n_uncond = sum(1 for p in train_pairs if not p.protein)
    print(
        f"device={device}  params={count_parameters(model):,}  "
        f"train={len(train_ds)} ({n_uncond} unconditional)  val={len(val_ds) if val_ds else 0}  "
        f"smiles_vocab={len(smiles_vocab)}"
    )

    ckpt_path = os.path.join(cfg.out_dir, "best.pt")
    history: List[Dict] = []
    best = float("inf")
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, cfg.grad_clip)
        va = run_epoch(model, val_loader, criterion, device) if val_loader else None
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        monitored = va if va is not None else tr
        if monitored < best:
            best = monitored
            save_checkpoint(ckpt_path, model, smiles_vocab, history, cfg)
        if epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs:
            msg = f"epoch {epoch:4d}  train_loss {tr:.4f}"
            if va is not None:
                msg += f"  val_loss {va:.4f}"
            print(msg)

    
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    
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
    st.add_argument("--val-by-protein", action="store_true",
                    help="keep each protein entirely in train or validation")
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
    p.add_argument("--num-layers", type=int, default=d.num_layers)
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
        val_by_protein=args.val_by_protein,
    )
    summary = train(pairs, cfg)
    print(f"best loss {summary['best_loss']:.4f}  checkpoint: {summary['checkpoint']}")


if __name__ == "__main__":
    main()
