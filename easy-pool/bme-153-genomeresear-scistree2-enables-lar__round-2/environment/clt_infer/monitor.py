"""Process boundary for an atlas and a causal sequence of plasma libraries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


class Monitor:
    """Starter with an invariant, uninformative population estimate."""

    def __init__(self, G):
        self.G = G

    def design(self, capacity, error, depth):
        return np.arange(capacity)

    def select(self, first, count, renewal, lag, purity, switch):
        return self.panel[:count]

    def update(self, alt, total):
        return np.full(self.G.shape[1], 1 / self.G.shape[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--atlas', type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        names = data['cell_names'].tolist()
    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    keep = [c not in excluded for c in names]
    model = Monitor(np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float))
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.pop('op')
        for key, value in msg.items():
            if isinstance(value, list):
                msg[key] = np.asarray(value)
        answer = np.asarray(getattr(model, op)(**msg))
        if op == 'design':
            model.panel = answer
        print(json.dumps(answer.tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
