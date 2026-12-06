"""
The model from "Progress measures for grokking via mechanistic interpretability"
(Nanda, Chan, Lieberum, Smith, Steinhardt, 2023): a one-layer transformer that learns

        (a + b) mod p

from 30% of all pairs. Input is three tokens: a, b, "=". The answer is read at "=".
No LayerNorm, no biases in attention, as in the paper, so the learned algorithm is easy to read.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    p: int = 113
    d: int = 128
    heads: int = 4
    d_mlp: int = 512
    n_ctx: int = 3


class OneLayer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.W_E = nn.Parameter(torch.randn(c.p + 1, c.d) / c.d ** 0.5)     # tokens 0..p-1, and "=" = p
        self.W_pos = nn.Parameter(torch.randn(c.n_ctx, c.d) / c.d ** 0.5)
        hd = c.d // c.heads
        self.W_Q = nn.Parameter(torch.randn(c.heads, c.d, hd) / c.d ** 0.5)
        self.W_K = nn.Parameter(torch.randn(c.heads, c.d, hd) / c.d ** 0.5)
        self.W_V = nn.Parameter(torch.randn(c.heads, c.d, hd) / c.d ** 0.5)
        self.W_O = nn.Parameter(torch.randn(c.heads, hd, c.d) / c.d ** 0.5)
        self.W_in = nn.Parameter(torch.randn(c.d, c.d_mlp) / c.d ** 0.5)
        self.b_in = nn.Parameter(torch.zeros(c.d_mlp))
        self.W_out = nn.Parameter(torch.randn(c.d_mlp, c.d) / c.d_mlp ** 0.5)
        self.b_out = nn.Parameter(torch.zeros(c.d))
        self.W_U = nn.Parameter(torch.randn(c.d, c.p) / c.d ** 0.5)
        self.cache = {}

    def forward(self, x, keep=False):
        c = self.c
        r = self.W_E[x] + self.W_pos                                          # (B, 3, d)
        q = torch.einsum("bpd,hde->bhpe", r, self.W_Q)
        k = torch.einsum("bpd,hde->bhpe", r, self.W_K)
        v = torch.einsum("bpd,hde->bhpe", r, self.W_V)
        scores = q @ k.transpose(-1, -2) / (c.d // c.heads) ** 0.5
        mask = torch.tril(torch.ones(c.n_ctx, c.n_ctx, dtype=torch.bool))
        attn = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        r = r + torch.einsum("bhpe,hed->bpd", attn @ v, self.W_O)
        pre = r[:, -1] @ self.W_in + self.b_in                                # only "=" matters
        act = F.relu(pre)
        out = r[:, -1] + act @ self.W_out + self.b_out
        if keep:
            self.cache = {"attn": attn[:, :, -1].detach(), "neurons": act.detach()}
        return out @ self.W_U                                                 # (B, p)
