from pathlib import Path
p=Path('tests/workloads.py')
s=p.read_text()
s=s[:s.index('REGIME_SPECS =')] + '''REGIME_SPECS = [
    ("R1_rhythms", "oscillations"),
    ("R2_sleep", "sleep"),
    ("R3_fast_activity", "fast_activity"),
    ("R4_evoked_and_spikes", "transients"),
    ("R5_switch_and_blink", "shifts"),
    ("R6_muscle_and_contact", "artifacts"),
]


def acquire(clean, groups, rng):
    """Simulated intermittent register offset after conditioning."""
    x = clean.astype(float)
    for row, g in zip(x, groups):
        count = rng.choice([[0,1,2], [1,2,4], [1,3,5], [0,2,4], [2,4,5], [3,5,6]][g])
        for b in rng.choice(6, count, replace=False):
            width = int(rng.choice([[3,7,12], [2,10,24], [1,5,9], [4,6,19],
                                    [1,13,21], [2,3,8,16]][g]))
            start = int(34 + 70*b + rng.integers(0, 35-width))
            offset = rng.choice([-1,1])*rng.choice([16,32,48])
            row[start:start+width] += offset
    return np.ascontiguousarray(x.astype(np.float32))


''' +s[s.index('def _bandpass_sos'):]
s=s.replace('20260719','11357611').replace('12 hidden clinical/physical EEG regimes (16 traces each = 192 shuffled)','12 EEG sources paired into 6 acquisition regimes')
s=s.replace('n)\n\n    # Verify positive','2*n)\n    x_ordered += rng.normal(0, 0.035, x_ordered.shape).astype(np.float32)\n    observed = acquire(x_ordered, regime_ids_ordered, rng)\n\n    # Verify positive')
s=s.replace('"x_shuffled": x_shuffled,','"x_shuffled": x_shuffled,\n        "observed": np.ascontiguousarray(observed[perm]),')
p.write_text(s)
