"""Band-limited minimum-curvature interpolation and per-lead power restoration."""
import numpy as np


def fourier_space(matrix, rhs):
    """Particular solution and free directions, with truncated rank per lead."""
    from scipy.linalg import solve_triangular
    from scipy.linalg.lapack import dtrcon

    q, r = np.linalg.qr(matrix, mode="complete")
    k = matrix.shape[-1]
    roots, spaces = [], []
    for orth, tri, data in zip(q, r[:, :k], rhs):
        # Screen before dividing. Near aliasing, even a consistent system
        # can amplify single-precision rounding more than the radio noise.
        reciprocal, info = dtrcon(tri)
        if info == 0 and reciprocal > 1e-4:
            coeff = solve_triangular(tri, data, trans="T")
            roots.append(orth[:, :k] @ coeff)
            spaces.append(orth[:, k:])
        else:
            left, singular, right = np.linalg.svd(tri)
            rank = np.count_nonzero(singular > 1e-4)
            vectors = orth[:, :k] @ left
            roots.append(vectors[:, :rank] @ ((right[:rank] @ data) / singular[:rank]))
            # Fit the unresolved modes from telemetry alongside the nullspace.
            spaces.append(np.column_stack((orth[:, k:], vectors[:, rank:])))
    sizes = np.array([b.shape[1] for b in spaces])
    basis = np.zeros((*matrix.shape[:2], sizes.max()), dtype="f")
    for dst, src in zip(basis, spaces):
        dst[:, :src.shape[1]] = src
    return np.stack(roots), basis, sizes


def recover(model, received, indices, side, sigma):
    blocks = received.reshape(-1,200)
    out = np.nan_to_num(blocks)
    # Smoothness precision over one second, weak level anchor.
    eye = np.eye(200,dtype='f')
    d1,d2 = (np.diff(eye,n=k,axis=0) for k in (1,2))
    precision = .005*eye + d1.T@d1 + .5*d2.T@d2
    # Real Fourier stopband basis, DC and Nyquist only occur once.
    f = np.fft.rfftfreq(800,.005)
    phase = np.outer(np.arange(800),f[(f>75)|(f<.5)])*(2*np.pi/200)
    stop = np.column_stack([np.cos(phase), np.sin(phase[:,1:-1])])/20
    n = 76
    x = out
    ii = np.arange(n)[:,None]
    missing = np.where(np.isnan(blocks))[1].reshape(n,80)
    P = precision[missing[:,:,None],missing[:,None,:]]
    base = (x@precision)[ii,missing]
    lost = np.where(np.isnan(received[0]))[1].reshape(19,320)
    root, basis, sizes = fourier_space(stop[lost], -x.reshape(19,800)@stop)
    x[ii,missing] = root.reshape(n,80)
    B = basis.reshape(n,80,-1)
    m = B.shape[-1]
    h = basis.transpose(0,2,1) @ (P@B).reshape(19,320,m)
    h += np.eye(m)*1e-6
    b = base+(P@x[ii,missing,None])[...,0]
    coef = np.linalg.solve(h,basis.transpose(0,2,1)@b.reshape(19,320,1))
    x[ii,missing] -= (basis@coef).reshape(n,80)
    # Commit on the energy sphere with no packet observations.
    result = out.reshape(received.shape)
    holes = np.isnan(received)
    known = np.where(holes, 0., received.astype("d"))
    budget = 800 - np.sum(known**2, axis=-1)
    estimate = result[holes].reshape(19,320).astype("d")
    estimate *= np.sqrt(budget.ravel() / np.sum(estimate**2, axis=1))[:,None]
    result[holes] = estimate.ravel()
    return result
