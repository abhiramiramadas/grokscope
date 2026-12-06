"""
Turn the training snapshots into the paper's progress measures and the explorer's data.

    python -m grok.analyze

For every snapshot:
  fourier    how strongly the number embeddings use each frequency k (waves cos/sin(2*pi*k*x/p))
  restricted loss: keep ONLY the key-frequency part of the logits  -> falls when the circuit forms
  excluded   loss: remove the key-frequency part, test on train data -> rises when the model
                   stops leaning on memorisation and starts leaning on the circuit
And at many snapshots: images of a few MLP neurons' activation over all 113 x 113 inputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import Config, OneLayer
from .train import CKPT, make_data

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

# paper -> ink -> accent colour ramp for activation maps
RAMP = np.array([[251, 248, 242], [214, 205, 186], [27, 34, 54], [184, 67, 27]], dtype=np.float32)


def colourise(a):
    """a in [0,1] -> RGB via a 4-stop ramp."""
    a = np.clip(a, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(a.astype(int), len(RAMP) - 2)
    f = (a - i)[..., None]
    return (RAMP[i] * (1 - f) + RAMP[i + 1] * f).astype(np.uint8)


def fourier_basis(p):
    """Orthonormal Fourier basis over Z_p: constant, then cos k, sin k for k = 1..p//2."""
    x = torch.arange(p).float()
    rows, names = [torch.ones(p) / math.sqrt(p)], ["const"]
    for k in range(1, p // 2 + 1):
        for f, nm in ((torch.cos, "cos"), (torch.sin, "sin")):
            v = f(2 * math.pi * k * x / p)
            rows.append(v / v.norm()); names.append(f"{nm}{k}")
    return torch.stack(rows), names                                      # (p, p)


def embed_fourier(W_E, p):
    """Norm of the embedding along each frequency (cos and sin combined)."""
    B, _ = fourier_basis(p)
    coef = B @ W_E[:p]                                                    # (p, d)
    norms = coef.norm(dim=1)
    return [float(torch.sqrt(norms[2 * k - 1] ** 2 + norms[2 * k] ** 2)) for k in range(1, p // 2 + 1)]


@torch.no_grad()
def main():
    run = torch.load(CKPT / "run.pt")
    c = Config(**run["config"]); p = c.p
    X, Y, tr, te = make_data(p)
    snaps = run["snaps"]
    model = OneLayer(c)

    # ---- key frequencies: the ones the final embedding uses
    model.load_state_dict(snaps[-1]["state"])
    final_f = np.array(embed_fourier(model.W_E, p))
    order = np.argsort(-final_f)
    key = [int(k) + 1 for k in order if final_f[k] > final_f.mean() + 2 * final_f.std()][:6]
    if len(key) < 3:
        key = [int(k) + 1 for k in order[:5]]
    print("key frequencies:", key)

    # basis over inputs (a,b) for cos/sin(w_k (a+b)) at the key frequencies
    a, b = X[:, 0].float(), X[:, 1].float()
    cols = []
    for k in key:
        for f in (torch.cos, torch.sin):
            v = f(2 * math.pi * k * (a + b) / p)
            cols.append(v / v.norm())
    Bk = torch.stack(cols, 1)                                             # (p^2, 2K)

    curves, fourier = [], []
    for s in snaps:
        model.load_state_dict(s["state"])
        L = model(X)                                                      # logits for all p^2 pairs
        mean = L.mean(0, keepdim=True)
        key_part = Bk @ (Bk.T @ (L - mean))
        restricted = F.cross_entropy(mean + key_part, Y).item()           # only the circuit
        excluded = F.cross_entropy((L - key_part)[tr], Y[tr]).item()     # everything but the circuit
        wn = sum(v.pow(2).sum() for v in s["state"].values()).sqrt().item()
        curves.append({"step": s["step"], "train_loss": s["train_loss"], "test_loss": s["test_loss"],
                       "train_acc": s["train_acc"], "test_acc": s["test_acc"],
                       "restricted": restricted, "excluded": excluded, "weight_norm": wn})
        fourier.append([round(v, 3) for v in embed_fourier(model.W_E, p)])

    # ---- phases (simple, transparent thresholds)
    steps = [r["step"] for r in curves]
    mem = next(r["step"] for r in curves if r["train_acc"] > 0.99)
    grok = next((r["step"] for r in curves if r["test_acc"] > 0.99), steps[-1])
    start = next((r["step"] for r in curves if r["step"] > mem and r["restricted"] < curves[0]["restricted"] * 0.5), mem)
    phases = {"memorised": mem, "circuit_forming": start, "grokked": grok}
    print("phases:", phases)

    # ---- neuron maps: 4 neurons that end up most tied to the key frequencies
    model.load_state_dict(snaps[-1]["state"])
    model(X, keep=True)
    acts = model.cache["neurons"]                                         # (p^2, d_mlp)
    score = (Bk.T @ (acts - acts.mean(0))).norm(dim=0) / (acts - acts.mean(0)).norm(dim=0).clamp(min=1e-6)
    neurons = score.argsort(descending=True)[:4].tolist()
    frame_ids = list(range(0, len(snaps), 2))
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    cols_n = 10
    rows_n = math.ceil(len(frame_ids) / cols_n)
    for j, n in enumerate(neurons):
        sheet = np.full((rows_n * p, cols_n * p, 3), 243, np.uint8)
        for fi, si in enumerate(frame_ids):
            model.load_state_dict(snaps[si]["state"])
            model(X, keep=True)
            m = model.cache["neurons"][:, n].view(p, p).numpy()
            m = m / (m.max() + 1e-6)
            r, cc = divmod(fi, cols_n)
            sheet[r * p:(r + 1) * p, cc * p:(cc + 1) * p] = colourise(m)
        Image.fromarray(sheet).save(DOCS / "img" / f"neuron{j}.png", optimize=True)

    out = {"p": p, "train_frac": len(tr) / (p * p), "key_frequencies": key, "phases": phases,
           "neurons": neurons, "frame_snaps": frame_ids, "sprite_cols": cols_n,
           "curves": curves, "fourier": fourier}
    (DOCS / "data").mkdir(exist_ok=True)
    (DOCS / "data" / "run.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote docs/data/run.json and 4 neuron sprite sheets")


if __name__ == "__main__":
    main()
