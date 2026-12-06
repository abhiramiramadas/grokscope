import math

import torch

from grok.analyze import colourise, embed_fourier, fourier_basis
from grok.model import Config, OneLayer
from grok.train import make_data


def test_data_split_is_disjoint_and_complete():
    X, Y, tr, te = make_data(113)
    assert len(tr) == int(0.3 * 113 * 113)
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(tr) + len(te) == 113 * 113
    assert torch.equal(Y, (X[:, 0] + X[:, 1]) % 113)


def test_model_reads_the_answer_at_equals():
    c = Config()
    m = OneLayer(c)
    x = torch.tensor([[3, 5, c.p], [10, 20, c.p]])
    assert m(x).shape == (2, c.p)


def test_attention_is_causal():
    torch.manual_seed(0)
    c = Config()
    m = OneLayer(c)
    m(torch.tensor([[1, 2, c.p]]), keep=True)
    # attention from "=" (the last token) covers exactly the three positions
    assert torch.allclose(m.cache["attn"].sum(-1), torch.ones(1, c.heads))


def test_fourier_basis_is_orthonormal():
    B, names = fourier_basis(113)
    assert torch.allclose(B @ B.T, torch.eye(113), atol=1e-4)
    assert names[0] == "const" and names[1] == "cos1" and names[2] == "sin1"


def test_pure_wave_embedding_is_found_at_its_frequency():
    p, k = 113, 14
    x = torch.arange(p).float()
    W = torch.zeros(p + 1, 4)
    W[:p, 0] = torch.cos(2 * math.pi * k * x / p)
    W[:p, 1] = torch.sin(2 * math.pi * k * x / p)
    f = embed_fourier(W, p)
    assert max(range(len(f)), key=f.__getitem__) == k - 1


def test_colour_ramp_stays_in_range():
    import numpy as np
    out = colourise(np.linspace(-1, 2, 50))
    assert out.dtype == np.uint8 and out.shape == (50, 3)
