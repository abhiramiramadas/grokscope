"""Render the README images from docs/data/run.json:  python -m grok.figure

  assets/grokking.gif   the whole run as an animation: curves with a moving cursor,
                        the embedding's frequency spectrum, and one neuron's activation map
  assets/curves.png     the four curves on one figure
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PAPER, INK, SOFT, RULE, ACC, GREEN, GOLD = "#f3eee4", "#1b2236", "#5b6072", "#cfc6b4", "#b8431b", "#2f6b4f", "#c08a1e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "axes.edgecolor": RULE})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=RULE, lw=0.5)


def main():
    R = json.loads((ROOT / "docs" / "data" / "run.json").read_text())
    cv = R["curves"]
    steps = np.array([c["step"] for c in cv])
    get = lambda k: np.array([c[k] for c in cv])
    (ROOT / "assets").mkdir(exist_ok=True)
    sprite = np.array(Image.open(ROOT / "docs" / "img" / "neuron0.png"))
    p, cols = R["p"], R["sprite_cols"]
    keys = set(R["key_frequencies"])

    # static curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    a1.semilogy(steps, get("train_loss").clip(1e-8), color=INK, lw=1.6, label="train")
    a1.semilogy(steps, get("test_loss").clip(1e-8), color=ACC, lw=1.6, label="test (unseen)")
    a2.semilogy(steps, get("restricted"), color=GREEN, lw=1.6, label="restricted (circuit only)")
    a2.semilogy(steps, get("excluded"), color=GOLD, lw=1.6, label="excluded (circuit removed)")
    for ax, t in ((a1, "loss"), (a2, "progress measures")):
        style(ax); ax.set_title(t, loc="left", fontsize=12, family="DejaVu Serif"); ax.legend(frameon=False); ax.set_xlabel("step")
        ax.axvspan(R["phases"]["circuit_forming"], R["phases"]["grokked"], color=GOLD, alpha=0.08, lw=0)
    fig.tight_layout(); fig.savefig(ROOT / "assets" / "curves.png", dpi=160); plt.close(fig)

    # animation
    frames = []
    idxs = list(range(0, len(cv), 2))
    for i in idxs:
        fig = plt.figure(figsize=(10, 3.3))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.8], wspace=0.32)
        a, b, n = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        a.semilogy(steps, get("train_loss").clip(1e-8), color=INK, lw=1.4, label="train")
        a.semilogy(steps, get("test_loss").clip(1e-8), color=ACC, lw=1.4, label="test")
        a.axvline(steps[i], color=INK, lw=1)
        style(a); a.legend(frameon=False, loc="upper right"); a.set_title(f"step {steps[i]:,}   test acc {cv[i]['test_acc']:.0%}", loc="left", fontsize=10)
        f = np.array(R["fourier"][i])
        b.bar(np.arange(1, len(f) + 1), f, color=[ACC if k + 1 in keys else INK for k in range(len(f))], width=0.8, alpha=0.9)
        b.set_ylim(0, max(max(R["fourier"][-1]), max(f)) * 1.05); style(b)
        b.set_title("embedding strength per frequency", loc="left", fontsize=10); b.set_xlabel("k")
        fi = min(i // 2, len(R["frame_snaps"]) - 1)
        r, c = divmod(fi, cols)
        n.imshow(sprite[r * p:(r + 1) * p, c * p:(c + 1) * p], interpolation="nearest")
        n.set_xticks([]); n.set_yticks([]); n.set_title("one neuron over all (a, b)", loc="left", fontsize=10)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert("P", palette=Image.ADAPTIVE, colors=96))
        plt.close(fig)
    frames += [frames[-1]] * 15
    frames[0].save(ROOT / "assets" / "grokking.gif", save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    print("wrote assets/grokking.gif and assets/curves.png", len(frames), "frames")


if __name__ == "__main__":
    main()
