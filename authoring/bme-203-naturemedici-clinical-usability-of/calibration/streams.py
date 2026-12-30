"""Generate one retrospective release at a time. No patient overlap between waves."""
import numpy as np
import torch
from populations import generate_population_cohort, _make_fresh_model, MASTER_SEED

REGIMES = [
    ("center_transfer", (0, 1, 6, 8)),
    ("followup_contraction", (9, 2, 3, 0)),
    ("testing_disruption", (4, 5, 1, 7)),
    ("acquisition_change", (6, 7, 10, 9)),
    ("case_mix_reversal", (8, 9, 2, 4)),
    ("leverage_and_access", (10, 11, 5, 3)),
]
STREAMS = 8
WAVES = 4


def release(model_cls, regime, stream, wave):
    seq = REGIMES[regime][1]
    sid = regime * STREAMS + stream
    profile = seq[(wave + stream) % WAVES]
    cid = sid * WAVES + wave
    _, x, m, t, d, y, pairs = generate_population_cohort(model_cls, profile, cid)
    # Same frozen panel throughout a stream, including after the site mix changes.
    model = _make_fresh_model(model_cls, MASTER_SEED + 73483 + 31 * sid, seq[stream % WAVES])
    rng = np.random.default_rng([MASTER_SEED, 313, cid])
    early = m.clone()
    patterns = m[:, 1:].long() @ torch.tensor([1, 2, 4])
    # Prepare matched release lots within recorded patterns. Turnaround times
    # change by wave. The resulting trajectories have even multiplicity.
    delay = np.array([[.17,.44,.56],[.55,.22,.36],[.25,.68,.31],[.31,.37,.70]])
    for code in range(8):
        idx = rng.permutation(np.flatnonzero(patterns.numpy() == code))
        known = rng.random((len(idx)//2, 3)) >= delay[(wave+regime)%4]
        early[idx, 1:] = m[idx, 1:] & torch.from_numpy(known.repeat(2, axis=0))
    # Earlier data cut includes censored records and immature outcomes.
    cutoff = torch.from_numpy(rng.choice([5., 6., 10., 12., 18., 24., 30.], len(m)))
    preview = ([z*early[:,j,None] for j,z in enumerate(x)], early,
               torch.minimum(t,cutoff), d*(t <= cutoff), y.clone())
    return model, preview, (x,m,t,d,y), pairs
