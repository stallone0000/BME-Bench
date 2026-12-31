"""Per-pair diagnostics using only the public encoder API and graded engine."""
import sys
import numpy as np
import torch
from generate_cases import generate_all_cases
from verify_main import compute_pair_metrics, METRIC_KEYS
from solver.diffeo import register
from models.lku2d import FeatureBank

torch.set_num_threads(1)
torch.manual_seed(0)
for seed in map(int, sys.argv[1:]):
    rows = []
    for i, (scan, truth) in enumerate(generate_all_cases(seed)):
        with torch.no_grad():
            features = FeatureBank().eval()(scan)
        u = register(features, scan['marks'])
        metrics, error = compute_pair_metrics(u, scan, truth)
        assert not error
        delta = 1.4*np.linalg.norm(u - truth['u_true'], axis=-1)
        rows.append([metrics[k] for k in METRIC_KEYS] +
                    [delta[truth['W_mask']].mean(), metrics['min_detJ'], metrics['max_norm']])
        if metrics['wall_mm'] > .28:
            print('outlier', seed, i, rows[-1])
        if i % 6 == 5:
            print(seed, i//6+1, np.round(np.mean(rows[-6:],0)[:6],6), flush=True)
    print('pooled', seed, np.round(np.mean(rows,0),6))
    print('worst', seed, np.round(np.array(rows).reshape(12,6,-1).mean(1).max(0),6))
