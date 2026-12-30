"""Private regression against the actual acquisition, without changing its RNG stream."""
import sys
import numpy as np
from model.geometry import rest_mesh
from phantom import generate, REGIMES

def capture(frame, event, arg):
    if event == 'return' and frame.f_code is generate.__code__:
        for key in ('offset', 'bias', 'ids', 's'):
            observed[key] = frame.f_locals[key].copy()

mesh = rest_mesh()
peak = 0.
min_count = np.inf
min_sv = np.inf
frames = 0
for i, name in enumerate(REGIMES):
    observed = {}
    sys.setprofile(capture)
    try:
        data, truth = generate(i, mesh)
    finally:
        sys.setprofile(None)
    slab = data['slab']
    ids, inverse = np.unique(slab, return_inverse=True)
    np.testing.assert_array_equal(slab, np.floor(data['xyz'][:,2]/8))
    np.testing.assert_array_equal(ids, observed['ids'])
    np.testing.assert_allclose(np.linalg.norm(observed['bias']), .36, atol=1e-14, rtol=0)
    shifts = observed['offset']
    mean = shifts.mean(axis=1)
    peak = max(peak, abs(mean).max())
    assert peak < 1e-14
    normals = data['normal'][:,:2]
    for weights in data['weight']:
        frames += 1
        for k in ids:
            rows = normals[(slab == k) & (weights > 0)]
            min_count = min(min_count, len(rows))
            assert np.linalg.matrix_rank(rows) == 2, (name, k)
            min_sv = min(min_sv, np.linalg.svd(rows, compute_uv=False)[-1])
    # Both alternative targets preserve the noiseless projection but violate registration.
    for sign in (-1, 1):
        d = sign*.8*observed['s']*np.array([1.,0.])
        alt = shifts-d
        np.testing.assert_allclose((truth[:,:,:2]+d)+alt[:,inverse], truth[:,:,:2]+shifts[:,inverse],
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(alt.mean(axis=1), -d[:,0], atol=1e-14, rtol=0)
        assert np.all(np.linalg.norm(alt.mean(axis=1),axis=1) > .039)
assert frames == 84
print(f'{frames} frames, max absolute shift mean {peak:.3g} mm, minimum visible slab count {min_count}, minimum singular value {min_sv:.6g}')
