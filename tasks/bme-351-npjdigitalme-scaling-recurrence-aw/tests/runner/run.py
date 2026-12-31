"""Public entry point. Inputs are records only."""
import numpy as np
import torch
import sys
if __name__ == "__main__":
    sys.path.insert(0, "/workspace")
from dataset import UnifiedSeqEHRDataset
from model import load_decoder


def repair(net, panel):
    evidence = UnifiedSeqEHRDataset().reconcile(panel)
    return net.scenarios(panel, evidence)


if __name__ == '__main__':
    torch.set_num_threads(2)
    net = load_decoder()
    for name in sys.argv[1:]:
        with np.load(name, allow_pickle=False) as z:
            panel = dict(z)
        first, mass = repair(net, panel)
        np.savez(name+'.out', first=first, mass=mass)
