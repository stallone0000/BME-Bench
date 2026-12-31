import sys

import numpy as np
import torch
from legacy import study
from stream import track
from verify import check_hard_geometry, score_study

torch.set_num_threads(1)
for seed in map(int, sys.argv[1:]):
    scores = []
    for i in range(12):
        row = []
        for j in range(10):
            frames, truth = study(seed, i, j)
            seq = (
                (float(x[0]), x[1:-96].reshape(48, 48), x[-96:].reshape(2, 48))
                for x in frames
            )
            pred = np.stack(list(track(seq)))
            assert check_hard_geometry(pred)[0]
            row.append([v.mean() for v in score_study(pred, truth).values()])
        scores.append(np.mean(row, axis=0))
        print(seed, i, *scores[-1], flush=True)
    print(seed, "pooled", *np.mean(scores, axis=0))
