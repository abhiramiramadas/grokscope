# Grokscope

**Watch a neural network go from memorising to understanding.**

A one-layer transformer is taught addition on a clock with 113 hours: `(a + b) mod 113`. It memorises its training examples almost immediately, and fails on everything else. Then, thousands of steps later, it suddenly gets it: 100% on pairs it has never seen. This repo reproduces that effect (*grokking*) from scratch, measures what happens inside the network while it happens, and lets you scrub through the whole thing.

### → [Open the explorer](https://abhiramiramadas.github.io/grokscope/)

![Training, animated: loss with a moving cursor, the embedding's frequency spectrum, and one neuron's activation over all inputs](assets/grokking.gif)

*Left: loss on training pairs vs unseen pairs. Middle: how strongly the number embeddings use each wave frequency k. Right: one MLP neuron's activation over all 113 × 113 inputs. Noise and speckle at the start; three frequencies and a regular lattice at the end.*

---

## What happened in this run

| | Step | What you see |
|---|---|---|
| **Memorised** | 200 | 100% on training pairs. Under 3% on unseen ones. |
| **Circuit forming** | 2,200 – 5,500 | Accuracy barely moves, but inside, a wave-based circuit is growing. |
| **Grokked** | 5,500 | Over 99% on unseen pairs. 100% from step 6,000. |

Accuracy makes it look sudden. The paper's two hidden measures show it isn't:

| Step | Test accuracy | Restricted loss *(circuit only)* | Excluded loss *(circuit removed)* | Weight norm |
|---|---|---|---|---|
| 1,000 | 2.6% | 3.22 | 0.002 | 59.1 |
| 3,000 | 10.5% | 1.24 | 2.71 | 54.7 |
| 4,000 | 26% | **0.14** | 7.53 | 54.5 |
| 6,000 | 100% | 0.00 | 17.3 | 40.7 |
| 18,000 | 100% | 0.00 | 30.2 | 34.1 |

- **Restricted loss** keeps only the part of the network's output that comes from its key frequencies. By step 4,000 that part alone almost solves the task, while overall test accuracy is still 26%. The circuit was there; the memorised answers were drowning it out.
- **Excluded loss** removes that part and tests on the *training* data. It climbs from 0.002 to 30: the network stops relying on memorised answers.
- **Weight decay is the driver.** Memorising 3,830 pairs needs large, scattered weights; the wave algorithm needs far fewer. The total weight norm falls from 59 to 34.

![Loss and progress measures](assets/curves.png)

## What the network learned

The paper reverse-engineered this exact setup. The trained network doesn't add the way we do; it uses rotations:

1. **Numbers become waves.** Each number `a` is embedded as `cos(wa), sin(wa)` for a few key frequencies. Here those are **k = 8, 21 and 1** (the paper found a different set; it depends on the random seed). They grow from 6% of the embedding's strength at the start to 53% at the end.
2. **Combine.** Attention and the MLP multiply the two waves together to get `cos(w(a+b))` and `sin(w(a+b))`. This is the angle-addition identity from school trigonometry.
3. **Score every answer.** The output for each candidate `c` is proportional to `cos(w(a+b−c))`, which peaks exactly when `c = a + b`.
4. **Vote.** Only the true answer peaks on every key frequency at once. Wrapping around 113 comes for free, because waves wrap.

A side note: the loss curves have regular spikes. That's a known instability of the Adam optimiser on tiny, well-fit problems (sometimes called the "slingshot" effect). It doesn't stop the run from grokking.

---

## What's here

```
grok/
  model.py     the one-layer transformer (no LayerNorm, as in the paper)
  train.py     full-batch AdamW, weight decay 1.0, 181 snapshots over 18,000 steps
  analyze.py   Fourier analysis, restricted & excluded loss, neuron activation maps
  figure.py    the GIF and curves above
docs/          the explorer (static HTML, no build step)
tests/         6 tests
```

## Run it

```bash
git clone https://github.com/abhiramiramadas/grokscope
cd grokscope
pip install -r requirements.txt

python -m grok.train      # ~35 min on a 2-core CPU
python -m grok.analyze    # progress measures + neuron maps -> docs/
python -m grok.figure     # README images
python -m pytest          # 6 tests

cd docs && python -m http.server 8000
```

The analysed run is committed, so the explorer works without training.

## Setup

Same as the paper: p = 113, 30% of the 12,769 pairs for training, one layer, d_model 128, 4 heads, 512 MLP neurons, no LayerNorm. Full-batch AdamW, learning rate 1e-3, weight decay 1.0, betas (0.9, 0.98).

## Reference

Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt. *Progress measures for grokking via mechanistic interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)

Grokking was first described by Power, Burda, Edwards, Babuschkin & Misra, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022.

MIT License · Abhirami Ramadas

## What I learned

**Something that looks sudden can be slow underneath.** Test accuracy jumped from 26% to 100% in a couple of thousand steps, which looks like a sudden "aha". But measuring the network's internal circuit showed it had been forming gradually for thousands of steps before. Weight decay drove it, slowly pushing out the memorised answers. The headline number hid the process.

More on [View Source](https://abhiramiramadas.github.io/view-source/projects/grokscope.html), where I explain the tech behind my projects in plain words.
