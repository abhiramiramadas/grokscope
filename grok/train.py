"""
Train the one-layer transformer on (a + b) mod 113 until it groks, saving snapshots along the way.

    python -m grok.train            # ~25 min on a laptop CPU

Setup follows Nanda et al. (2023): 30% of the 12,769 pairs for training, full-batch AdamW,
lr 1e-3, weight decay 1.0, betas (0.9, 0.98). Weight decay is what eventually pushes the
network from memorising toward the compact, general algorithm.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Config, OneLayer

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints"


def make_data(p, frac=0.3, seed=0):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    X = torch.stack([a.flatten(), b.flatten(), torch.full((p * p,), p)], 1)
    Y = (a + b).flatten() % p
    perm = torch.randperm(p * p, generator=torch.Generator().manual_seed(seed))
    n = int(frac * p * p)
    return X, Y, perm[:n], perm[n:]


def main(steps=18000, snap_every=100, seed=0):
    torch.manual_seed(seed)
    c = Config()
    model = OneLayer(c)
    X, Y, tr, te = make_data(c.p, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    snaps, t0 = [], time.time()
    for step in range(steps + 1):
        loss = F.cross_entropy(model(X[tr]), Y[tr])
        if step % snap_every == 0:
            with torch.no_grad():
                lt = F.cross_entropy(model(X[te]), Y[te]).item()
                acc_tr = (model(X[tr]).argmax(-1) == Y[tr]).float().mean().item()
                acc_te = (model(X[te]).argmax(-1) == Y[te]).float().mean().item()
            snaps.append({"step": step, "train_loss": loss.item(), "test_loss": lt,
                          "train_acc": acc_tr, "test_acc": acc_te,
                          "state": {k: v.detach().clone() for k, v in model.state_dict().items()}})
            if step % 1000 == 0:
                print(f"{step:6d}  train {loss.item():.4f} ({acc_tr:.0%})  test {lt:.4f} ({acc_te:.0%})  {time.time() - t0:.0f}s", flush=True)
        if step == steps:
            break
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    CKPT.mkdir(exist_ok=True)
    torch.save({"config": c.__dict__, "train_idx": tr, "test_idx": te, "snaps": snaps}, CKPT / "run.pt")
    print("saved", len(snaps), "snapshots")


if __name__ == "__main__":
    main()
