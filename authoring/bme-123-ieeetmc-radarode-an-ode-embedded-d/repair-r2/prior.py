import numpy as np
from scipy.special import ndtr


def _refine_intervals(beats, length):
    """Condition close pairs on the narrow phase of an alternating drive."""
    r = beats[:, 0]
    rr = np.diff(r)
    if len(rr) < 7:
        return
    parity = int(np.median(rr[1::2]) < np.median(rr[::2]))
    short = rr[parity::2]
    long = rr[1-parity::2]
    floor = 108.0 if np.median(short) < 135 else 158.0
    if np.median(long) < floor + 12 or np.median(np.abs(short - floor - .75)) > 2:
        return

    # Marginalize over a uniform short interval with a Gaussian timing error.
    # Pairs are disjoint. Preserve their midpoint and the original beat order.
    sigma = 0.8
    lo = (floor - short) / sigma
    hi = lo + 1.5 / sigma
    norm = ndtr(hi) - ndtr(lo)
    shift = sigma * (np.exp(-0.5*lo**2) - np.exp(-0.5*hi**2))
    shift /= np.sqrt(2*np.pi) * np.maximum(norm, 1e-12)
    shift = np.clip(shift, -2.0, 2.0)
    trial = r.copy()
    trial[parity:-1:2] -= 0.5 * shift
    trial[parity+1::2] += 0.5 * shift
    # A reflection lock can displace one endpoint by many samples.
    # Use same-parity shape consistency to identify the less reliable endpoint.
    for j in np.flatnonzero(np.abs(short - floor - .75) > 4.0):
        left = parity + 2*j
        indices = (left, left + 1)
        profile = np.array([np.median(beats[i % 2::2, 1:], axis=0) for i in indices])
        mismatch = np.linalg.norm(beats[left:left+2, 1:] - profile, axis=1)
        bad = int(np.argmax(mismatch))
        if mismatch[bad] < 0.5 or mismatch[bad] < 1.5 * mismatch[1-bad]:
            continue
        i = indices[bad]
        proposal = trial.copy()
        proposal[left + 1 - bad] = r[left + 1 - bad]
        proposal[i] = r[left + 1 - bad] + (2 * bad - 1) * (floor + .75)
        if np.min(np.diff(proposal)) >= 90.00001 and proposal[0] >= 0 and proposal[-1] < length:
            trial = proposal
            beats[i,1:] = profile[bad]
    if np.min(np.diff(trial)) >= 90.00001:
        r[:] = trial
