"""Frozen two-site representation interface."""
from types import SimpleNamespace
import numpy as np
import torch
from graph_model import Transfer, drop_feature
from embeddings import Episodes

# Dense blocks are small. Avoid oversubscribing the worker.
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def propagation(edges):
    a = edges + 12 * torch.eye(len(edges))
    scale = a.sum(1).rsqrt()
    return scale[:, None] * a * scale


def encode(x, adj):
    h = x.shape[1]
    model = Transfer(dict(num_hidden=h, num_proj_hidden=h, tau=0.5,
                          activation='prelu', base_model='GCNConv', num_layers=2))
    model.encoder.activation.weight.data.fill_(1.)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    full = propagation(adj)

    def view():
        keep = torch.triu(torch.rand_like(adj) >= .2, diagonal=1)
        return model(drop_feature(x, .2), propagation(adj * (keep | keep.T)))

    for _ in range(3):
        optimizer.zero_grad()
        model.loss(view(), view()).backward()
        optimizer.step()
        optimizer.zero_grad()
        model.kl_loss(x, full).backward()
        optimizer.step()
    return model.eval(), model(x, full).detach()


def lookup(table, ids):
    n, h = table.shape
    config = SimpleNamespace(vocab_size=n, hidden_size=h, max_age=100,
                             max_visit_rank=2, max_record_rank=3, max_domain=5,
                             layer_norm_eps=1e-5, hidden_dropout_prob=0., to_dict=dict)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(17)
        layer = Episodes(config).eval()
        for m in layer.modules():
            if isinstance(m, torch.nn.Embedding):
                m.weight.mul_(.15)
        layer.concept_embeddings.weight.copy_(table)
        z = layer(ids, torch.full_like(ids, 60), torch.ones_like(ids),
                  torch.arange(1, 3)[None, :, None], torch.arange(1, 5)[None, None, :])
        return layer, z


def run(data):
    summaries = []
    for key in ('ref', 'ext'):
        torch.random.default_generator.manual_seed(71)
        x, a, v = [data[key + k] for k in ('_x', '_adj', '_visits')]
        model, feat = encode(torch.tensor(x), torch.tensor(a))
        layer, tokens = lookup(feat, torch.tensor(v))
        summaries.append(layer.summarize(feat.numpy().copy(), a, v, tokens.numpy()))
    return model.crosswalk(*summaries, data['pins'])


def validate(p, pins):
    if not isinstance(p, np.ndarray) or p.dtype != np.float64 or p.shape != (*pins.shape, 10):
        raise ValueError('expected float64 family by variant by variant')
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or abs(p.sum(2)-1).max() > 1e-7:
        raise ValueError('invalid distribution')
    fixed = pins >= 0
    locked = (np.eye(10)[pins] * fixed[...,None]).sum(1)
    if ((p[fixed] != np.eye(10)[pins[fixed]]).any() or
            (p * locked[:,None,:] * (~fixed[...,None])).any()):
        raise ValueError('certified mapping conflict')
