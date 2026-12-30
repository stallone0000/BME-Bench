from pathlib import Path
p=Path('tests/b_phantom_gen.py')
s=p.read_text().replace('across 12 hidden regimes','with interleaved orthogonal readouts')
s=s[:s.index('    high_noise:')]+'''    motion: float
    distortion: float
    packet_gain: float
'''+s[s.index('    noise_sigma:'):]
s=s[:s.index('    extreme_geom:')]+s[s.index('    fallback_mode:'):]
s=s[:s.index('    # 7 Low')]+'''    RegimeSpec("motion", 2.1, .85, .10, .009, .045, .03, .19, 0., 2.4, 2.4, .013, 1.85, .17, 18., False, "none", True),
    RegimeSpec("distortion", 1.4, 1.65, .08, .010, .055, .02, 0., .075, 2.6, 2.6, .014, 1.85, .18, 18., False, "half", False),
    RegimeSpec("resection", 1.7, 1.20, .10, .012, .045, .03, .18, 0., 2.5, 2.5, .014, 1.85, .24, 19., True, "none", False),
    RegimeSpec("compound", 2., 1.50, .14, .014, .065, .04, .20, .065, 2.6, 2.6, .015, 1.85, .21, 18., True, "half", True),
)


'''+s[s.index('def _rot_matrix'):]
s=s[:s.index('def _make_shape')]+'''def _make_shape_and_spacing(rng, case_idx):
    shape = ((30, 34, 28), (32, 30, 32), (28, 32, 34))[case_idx % 3]
    spacing = rng.uniform([4.0, 4.5, 4.8], [4.5, 5.1, 5.5])
    return shape, np.round(spacing, 3)


def acquire(pre, q, brain, spacing, rng, spec):
    # Residual echo displacement expressed in baseline physical coordinates.
    b = _smooth_field(rng, brain.shape, spacing, 26.)
    b -= b[brain].mean()
    b *= spec.distortion / b[brain].std()
    b = np.clip(b, -4., 4.)
    result = []
    for m, axis in enumerate((2, 1)):
        packet = np.indices(brain.shape, sparse=True)[axis] % 4
        offsets = rng.normal(size=(4, 3))
        offsets -= offsets.mean(0)
        offsets *= spec.motion / np.sqrt(np.mean(np.sum(offsets**2, axis=1)))
        gains = rng.uniform(-1., 1., 4)
        gains -= gains.mean()
        gains *= spec.packet_gain / max(np.abs(gains))
        pos = q + np.moveaxis(offsets[packet]/spacing, -1, 0)
        pos[0] += (1-2*m) * b / spacing[0]
        result.append((1+gains[packet]) * map_coordinates(
            pre[m].astype(float), pos, order=3, mode='nearest', prefilter=True))
    return result


'''+s[s.index('def generate_phantom_case'):]
s=s.replace('_make_shape_and_spacing(rng, spec, case_idx)','_make_shape_and_spacing(rng, case_idx)')
s=s[:s.index('    post_t1 = map_')]+'''    post_t1, post_t2 = acquire(pre, q_rev, brain, spacing, rng, spec)

'''+s[s.index('    # Independent follow-up'):]
s=s.replace('    # Also enforce exact ties on fallback-off cases in R08/R12','    # Preserve scores on the core').replace('        "high_noise": spec.high_noise,\n','')
s=s.replace('    # Outside follow > 0, clean post signal remains the exact order-3 spline warped pre per CONTRACT.md!','    # Labels and skull support are defined in the nominal, motion-free frame.')
p.write_text(s)
