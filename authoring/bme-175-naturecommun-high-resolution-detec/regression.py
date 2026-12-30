"""Independent-factor regressions. Keep the original observation and scoring code."""
import sys
sys.path[:0] = ['/workspace', '/tests']
import numpy as np
import generator as gen
from scoring import validate_runs_and_decode, score_panel, aggregate_metrics
from pipeline import call

for i, (lo, hi, duration, shared, private) in enumerate([
        (3,18,2.4, (7,9), (4,6)),
        (25,78,2.4, (3,5), (2,3)),
        (3,18,7., (7,9), (4,6)),
        (3,18,2.4, (1,2), (1,2))]):
    cfg = dict(gen.REGIMES[0], ado_mean_len=duration,
               n_shared_per_lineage=shared, n_private_per_cell=private)
    def draw(rng, focal_prob, max_len):
        return int(rng.integers(lo, hi + 1))
    gen._sample_event_length = draw
    results = []
    for j in range(3):
        rng = np.random.default_rng(635107 + 31*i+j)
        y, group, events = gen._place_truth_events(rng,144,1280,8,cfg)
        data = gen._simulate_observations(rng,y,group,cfg)
        mat, runs = validate_runs_and_decode(call(data),144,1280)
        results.append(score_panel(mat,runs,y,events))
    print(lo,hi,duration,shared,private,aggregate_metrics(results),flush=True)
