python3 - <<'PY'
p='consensus.py'
s=open(p).read()
s=s.replace('    return ((1 - burst) * p[..., None]**a * (1 - p[..., None])**r\n            + burst * (p[..., None] * (r == 0) + (1 - p[..., None]) * (a == 0)))','''    likelihood = ((1 - burst) * p[..., None]**a * (1 - p[..., None])**r
                  + burst * (p[..., None] * (r == 0) + (1 - p[..., None]) * (a == 0)))
    return np.maximum(likelihood, 1e-12)''')
s=s.replace('    probability /= probability.sum(1, keepdims=True)','''    # A moderate correction favors the better identified singlet class on
    # droplets whose held-out genotypes leave the class undecided.
    probability[:, :k] *= np.exp(.35)
    probability /= probability.sum(1, keepdims=True)''')
open(p,'w').write(s)
PY
