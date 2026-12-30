import numpy as np


def predict(r):
    unit = r['xyz'] @ r['poles'].T
    G = np.polynomial.legendre.legval(unit, r['coeff'])
    G = (G-G.mean(0))/G.std(0)
    return reconstruct(r, G)




def reconstruct(r, G):
    # Minimum MSE spatial estimator, using the prior-mean onset and
    # marginal fault covariance. Report the sensor priors.
    H = (r['leads'] @ np.column_stack([G, r['ocular']]))*r['amp'][:, None]
    D = r['leads']
    p, sd, _ = r['fault']
    B, M, L = r['y'].shape
    gap = int(r['gap'][0])
    start, cut = gap//2, M//2
    noise = np.eye(M)*r['sigma'][:, :, None]**2
    noise += p*sd**2/(M+1)*(D @ D.transpose(0, 2, 1))
    cov = H@H.transpose(0, 2, 1)+noise
    y = r['y'].copy()
    y[:, cut:] = np.roll(y[:, cut:], start, axis=2)
    source = H[:, :cut].transpose(0, 2, 1)@np.linalg.solve(cov[:, :cut, :cut], y[:, :cut])
    burst = slice(start, start+L-gap)
    source[:, :, burst] = H.transpose(0, 2, 1)@np.linalg.solve(cov, y[:, :, burst])
    source *= r['amp'][:, :, None]
    wave = (G@source[:, :G.shape[1]]).transpose(1, 0, 2).reshape(1, len(G), -1)
    clock = np.ones((B, gap+1))/(gap+1)
    contacts = np.column_stack([p/(M+1)*np.any(D!=0, axis=1), np.full(B, 1-p)])
    wave /= np.maximum(1., np.abs(wave).max(axis=1, keepdims=True)/14.999)
    return wave, clock, contacts
