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
from scipy.special import betaln, gammaln, logsumexp
from numpy.polynomial.hermite import hermgauss

_GH_X, _GH_W = hermgauss(7)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_LOGW = np.log(_GH_W / np.sqrt(np.pi))

def evidence(table, qc, states):
    obs = table['OBS'].astype(np.float64)
    exp = np.maximum(table['EXP'].astype(np.float64), 1e-6)
    a = table['A'].astype(np.float64)
    b = table['B'].astype(np.float64)
    tot = table['TOTAL'].astype(np.float64)
    c, m = obs.shape
    s = len(states)

    # Diploid-masked iterative median polish (downweight extreme RDR or extreme BAF bins)
    log_rdr = np.log((obs + 0.5) / exp)
    baf = table['BAF'].astype(np.float64)
    # Initial mask: bins that look heterozygous if alleles observed
    het_ok = (tot < 5.0) | (baf > 0.25)
    alpha = np.zeros(c, dtype=np.float64)
    beta = np.zeros(m, dtype=np.float64)
    for it in range(5):
        res = log_rdr - beta[None, :]
        for ci in range(c):
            mask = het_ok[ci] if it > 0 else np.ones(m, dtype=bool)
            if np.sum(mask) < 20:
                mask = np.ones(m, dtype=bool)
            alpha[ci] = np.median(res[ci, mask])
        res2 = log_rdr - alpha[:, None]
        for j in range(m):
            mask = het_ok[:, j] if it > 0 else np.ones(c, dtype=bool)
            if np.sum(mask) < 10:
                mask = np.ones(c, dtype=bool)
            beta[j] = np.median(res2[mask, j])
        beta -= np.median(beta)
        # Update mask to keep near-diploid bins
        r_now = log_rdr - alpha[:, None] - beta[None, :]
        het_ok = ((tot < 5.0) | (baf > 0.28)) & (np.abs(r_now) < 0.35)

    log_base = np.log(exp) + alpha[:, None] + beta[None, :]
    sigma = qc['sigma'][:, None]
    err = qc['error'][:, None]
    prec = qc['precision'][:, None]

    # Precompute Gauss-Hermite log-mu grid per cell-bin (c, m, 7)
    log_mu0 = log_base[:, :, None] + sigma[:, :, None] * _GH_Z[None, None, :]
    log_fact = gammaln(obs + 1.0)

    ll = np.zeros((c, m, s, 3), dtype=np.float64)
    pos = tot > 0
    comb = np.zeros((c, m), dtype=np.float64)
    if np.any(pos):
        comb[pos] = gammaln(tot[pos] + 1.0) - gammaln(a[pos] + 1.0) - gammaln(b[pos] + 1.0)

    # Cache depth & allele log-likelihoods by unique (d_tot, f_maj)
    depth_cache = {}
    allele_cache = {}

    for si in range(s):
        c1, c2 = float(states[si, 0]), float(states[si, 1])
        for ai in range(3):
            if c2 == 0.0 or ai == 0:
                d1, d2 = c1, c2
            elif ai == 1:
                d1, d2 = 0.075 * c1, c2
            else:
                d1, d2 = c1, 0.075 * c2
            dtot = round(d1 + d2, 6)
            if dtot not in depth_cache:
                lr = np.log(0.5 * dtot)
                lm = np.clip(log_mu0 + lr, -20.0, 20.0)
                mu = np.exp(lm)
                term = obs[:, :, None] * lm - mu - log_fact[:, :, None] + _GH_LOGW[None, None, :]
                depth_cache[dtot] = logsumexp(term, axis=-1)

            f_key = round(min(d1, d2) / (d1 + d2), 6)
            if f_key not in allele_cache:
                a_ll = np.zeros((c, m), dtype=np.float64)
                if np.any(pos):
                    q = (1.0 - err) * f_key + err * (1.0 - f_key)
                    al = np.clip(prec * q, 1e-4, None)
                    be = np.clip(prec * (1.0 - q), 1e-4, None)
                    l1 = comb + betaln(a + al, b + be) - betaln(al, be)
                    l2 = comb + betaln(b + al, a + be) - betaln(al, be)
                    mx = np.maximum(l1, l2)
                    a_ll[pos] = (mx + np.log(0.5 * np.exp(l1 - mx) + 0.5 * np.exp(l2 - mx)))[pos]
                allele_cache[f_key] = a_ll

            ll[:, :, si, ai] = depth_cache[dtot] + allele_cache[f_key]
    return ll
