
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from .tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID


@dataclass
class ModelConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_src_len: int = 512
    max_tgt_len: int = 128

    def to_dict(self) -> Dict:
        return asdict(self)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (batch-first)."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal positional encoding")
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds maximum {self.pe.size(1)}")
        return x + self.pe[:, : x.size(1)]


class ProteinToSmilesTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.cfg = cfg
        self.scale = math.sqrt(cfg.d_model)

        self.src_emb = nn.Embedding(cfg.src_vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(cfg.tgt_vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.src_pos = PositionalEncoding(cfg.d_model, cfg.max_src_len)
        self.tgt_pos = PositionalEncoding(cfg.d_model, cfg.max_tgt_len)
        self.drop = nn.Dropout(cfg.dropout)

        enc_layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.nhead, cfg.dim_feedforward, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        # enable_nested_tensor=False: nested tensors are incompatible with norm_first=True
        self.encoder = nn.TransformerEncoder(
            enc_layer, cfg.num_encoder_layers,
            norm=nn.LayerNorm(cfg.d_model), enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer, cfg.num_decoder_layers, norm=nn.LayerNorm(cfg.d_model)
        )
        self.out = nn.Linear(cfg.d_model, cfg.tgt_vocab_size)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # keep the padding embeddings at zero after xavier init
        with torch.no_grad():
            self.src_emb.weight[PAD_ID].zero_()
            self.tgt_emb.weight[PAD_ID].zero_()

    # ------------------------------------------------------------------ components
    def encode(self, src: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.src_pos(self.src_emb(src) * self.scale))
        return self.encoder(x, src_key_padding_mask=src_pad_mask)

    def decode(
        self, tgt_in: torch.Tensor, memory: torch.Tensor, src_pad_mask: torch.Tensor
    ) -> torch.Tensor:
        """Returns logits (B, T, V). Causal masking makes a target padding mask
        unnecessary: PAD only ever appears *after* real tokens, which therefore can never
        attend to it."""
        t = tgt_in.size(1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        y = self.drop(self.tgt_pos(self.tgt_emb(tgt_in) * self.scale))
        h = self.decoder(
            y, memory, tgt_mask=causal, memory_key_padding_mask=src_pad_mask
        )
        return self.out(h)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_pad_mask = src.eq(PAD_ID)
        memory = self.encode(src, src_pad_mask)
        return self.decode(tgt_in, memory, src_pad_mask)

    # ------------------------------------------------------------------- sampling
    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Autoregressively sample token ids. Returns (B, L) starting with BOS; samples
        that finish early are padded with PAD after their EOS.

        temperature <= 0 means greedy decoding. top_k = 0 disables top-k filtering."""
        was_training = self.training
        self.eval()
        try:
            max_len = min(max_len or self.cfg.max_tgt_len, self.cfg.max_tgt_len)
            batch = src.size(0)
            device = src.device
            src_pad_mask = src.eq(PAD_ID)
            memory = self.encode(src, src_pad_mask)

            ys = torch.full((batch, 1), BOS_ID, dtype=torch.long, device=device)
            finished = torch.zeros(batch, dtype=torch.bool, device=device)
            for _ in range(max_len - 1):
                logits = self.decode(ys, memory, src_pad_mask)[:, -1, :].clone()
                logits[:, [PAD_ID, BOS_ID, UNK_ID]] = float("-inf")
                if temperature <= 0:
                    nxt = logits.argmax(dim=-1)
                else:
                    logits = logits / temperature
                    if top_k and top_k < logits.size(-1):
                        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                        logits = logits.masked_fill(logits < kth, float("-inf"))
                    probs = torch.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
                ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
                finished |= nxt.eq(EOS_ID)
                if bool(finished.all()):
                    break
            return ys
        finally:
            self.train(was_training)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
