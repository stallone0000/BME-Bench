from pathlib import Path
import sys
p=Path(sys.argv[1])
s=(Path('r4/probe3/factors.inc')).read_text()
s=s.replace('44.0, 1350.0, 128.0','50.0, 2100.0, 142.0')
start=s.index('        ds =')
end=s.index('        def unpack')
s=s[:start]+'''        # Couple supported values on a ray through the small organ bank.
        # Diagonalize I + V_ray V_ray.T after scaling the field diagonal.
        scale = 1 / np.sqrt(1 + np.sum(U * U, axis=1)[j])
        order = np.argsort(j)
        offsets = np.r_[0, np.cumsum(np.bincount(j, minlength=A.shape[1]))]
        blocks = []
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            ids = order[lo:hi]
            if not len(ids):
                continue
            v = V[i[ids]] * scale[ids, None]
            q, sig, _ = np.linalg.svd(v, full_matrices=False)
            block = np.eye(len(ids)) + (q * (1 / np.sqrt(1 + sig**2) - 1)) @ q.T
            blocks.append(scipy.sparse.csr_matrix(block * scale[ids[0]]))
        support = scipy.sparse.block_diag(blocks, format="csr")
        inverse = np.argsort(order)

        def sparse_step(delta):
            return (support @ delta[order])[inverse]

'''+s[end:]
s=s.replace('ds * z[-i.size :]','sparse_step(z[-i.size :])').replace('ds * J[i, j] * (d >= 0)','sparse_step(J[i, j] * (d >= 0))')
s=s.replace('data, 175)','data, 140)')
p.write_text(s)
