"""In-memory adapter for normalized bins and phased pileups."""
import numpy as np
import pandas as pd


def prep_input_table(data):
    shape = data['A'].shape
    cell_table = pd.DataFrame({k: data[k].ravel() for k in ('A', 'B')})
    b = pd.DataFrame({k: data[k].ravel() for k in ('obs', 'expected')})
    rdr = b['obs'].values/b['expected'].values
    cell_table.loc[:,'TOTAL'] = cell_table['A'] + cell_table['B']
    cell_table.loc[:,'pBAF'] = cell_table['B'] / (cell_table['TOTAL'] + 1e-10)
    cell_table.loc[:,'BAF'] = cell_table['pBAF'].apply(lambda x: min(x, 1-x))
    cell_table.loc[:,'MAJOR'] = cell_table[['A','B']].max(axis=1)
    cell_table.loc[:,'MINOR'] = cell_table[['A','B']].min(axis=1)
    cell_table['RDR'] = rdr
    cell_table['OBS'] = b['obs']
    cell_table['EXP'] = b['expected']
    return {k: cell_table[k].to_numpy().reshape(shape) for k in cell_table}


# EDIT BELOW
from scipy.special import betaln, gammaln

def evidence(table, qc, states):
    obs = table['OBS'].astype(np.float64)
    exp = table['EXP'].astype(np.float64)
    a = table['A'].astype(np.float64)
    b = table['B'].astype(np.float64)
    tot = table['TOTAL'].astype(np.float64)
    c, m = obs.shape
    s = len(states)

    # Iterative median polish for cell library offset alpha_c and locus bias beta_j
    log_rdr = np.log((obs + 0.5) / np.maximum(exp, 1e-6))
    alpha = np.zeros(c, dtype=np.float64)
    beta = np.zeros(m, dtype=np.float64)
    for _ in range(4):
        alpha = np.median(log_rdr - beta[None, :], axis=1)
        beta = np.median(log_rdr - alpha[:, None], axis=0)
        beta -= np.median(beta)
    alpha = np.median(log_rdr - beta[None, :], axis=1)
    log_rdr_norm = log_rdr - alpha[:, None] - beta[None, :]

    sigma = qc['sigma'][:, None]
    err = qc['error'][:, None]
    prec = qc['precision'][:, None]

    ll = np.zeros((c, m, s, 3), dtype=np.float64)
    pos = tot > 0
    comb = np.zeros((c, m), dtype=np.float64)
    if np.any(pos):
        comb[pos] = gammaln(tot[pos] + 1.0) - gammaln(a[pos] + 1.0) - gammaln(b[pos] + 1.0)

    for si in range(s):
        c1, c2 = float(states[si, 0]), float(states[si, 1])
        for ai in range(3):
            if c2 == 0.0 or ai == 0:
                d1, d2 = c1, c2
            elif ai == 1:
                d1, d2 = 0.075 * c1, c2
            else:
                d1, d2 = c1, 0.075 * c2
            dtot = d1 + d2
            rel = 0.5 * dtot
            mu_log = np.log(rel)
            # Variance-stabilized Gaussian approximation to Poisson-lognormal
            var = sigma * sigma + 1.0 / np.maximum(exp * rel, 1.0)
            d_ll = -0.5 * ((log_rdr_norm - mu_log) ** 2) / var - 0.5 * np.log(var)

            f = d1 / dtot
            q = (1.0 - err) * f + err * (1.0 - f)
            a_ll = np.zeros((c, m), dtype=np.float64)
            if np.any(pos):
                al = np.clip(prec * q, 1e-4, None)
                be = np.clip(prec * (1.0 - q), 1e-4, None)
                l1 = comb + betaln(a + al, b + be) - betaln(al, be)
                l2 = comb + betaln(b + al, a + be) - betaln(al, be)
                mx = np.maximum(l1, l2)
                a_ll[pos] = (mx + np.log(0.5 * np.exp(l1 - mx) + 0.5 * np.exp(l2 - mx)))[pos]
            ll[:, :, si, ai] = d_ll + a_ll
    return ll
