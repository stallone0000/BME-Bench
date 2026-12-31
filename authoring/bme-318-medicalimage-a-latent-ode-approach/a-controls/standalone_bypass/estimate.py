import numpy as np
from modules import sample, N, R


def recover(case):
    f = case['fields'][:N]
    q = sample(case['bank'], case['times'])
    result = []
    for b in range(2):
        y = (case['xyz'][:, b]-case['ed'][b, :N]).ravel()
        ok = np.isfinite(y)
        X = np.einsum('vck,tp->tvckp', f, q).reshape(-1, 24)[ok]
        P = np.diag(1/case['scale'].ravel()**2)
        z = np.linalg.solve(X.T@X+P, X.T@y[ok]+P@case['mean'][b].ravel())
        result.append(z.reshape(8, 3))
    return np.stack(result), np.zeros((R, 2))
