"""Fixed report projection. Run separately for each statement group."""
import numpy as np
import torch
from ecg_loss import paired_loss


def predict(features, expert, machine):
    n = len(expert)
    x = torch.tensor(features, dtype=torch.float64)
    x = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), 1)
    y = torch.tensor(expert, dtype=torch.long)
    vocab = torch.eye(3, dtype=x.dtype)
    positives = vocab[y].bool()
    negatives = vocab[torch.tensor(machine, dtype=torch.long)].bool() & ~positives
    w = torch.zeros(x.size(1), 3, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=40, line_search_fn='strong_wolfe')

    def evaluate():
        opt.zero_grad()
        obj = paired_loss(x[:n] @ w, vocab, 1., positives, negatives, 0.5)
        obj = obj + .004 * w.square().sum()
        obj.backward()
        return obj

    opt.step(evaluate)
    return (x[n:] @ w.detach()).softmax(1).numpy()
