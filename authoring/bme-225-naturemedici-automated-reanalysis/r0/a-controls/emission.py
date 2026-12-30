from math import exp, inf, log, log1p


def emissions(case, *, log_space=False):
    """Return (evidence, conditional sibling carriage) by sharing, site, origin."""
    tables = [[] for _ in range(4)]
    for site in case['sites']:
        # Divide out the common all-reference likelihood including count factors.
        bias, error = site['bias'], site['error']
        alt = log(bias) - log(error)
        ref = log1p(-bias) - log1p(-error)
        ratios = [k * alt + (n - k) * ref for n, k in site['reads']]

        confirmed = site['confirmed']
        dn = 0.0 if confirmed else site['dn']
        novel = log(dn) if dn else -inf
        inherited = log1p(-dn)
        # Each origin has only two distinct likelihoods (shared or unshared).
        by_parent = []
        for p, parent in enumerate('MF'):
            if confirmed and confirmed != parent:
                by_parent.append([(-inf, 0.0)] * 2)
                continue
            row = []
            for shared in (0, 1):
                old = inherited + ratios[p] + shared * ratios[2]
                peak = max(old, novel)
                a, b = exp(old - peak), exp(novel - peak)
                row.append((peak + log(a + b), shared * a / (a + b)))
            by_parent.append(row)

        # A single site offset preserves the relative evidence for all four
        # sharing states. Keep log weights through phasing for deep blocks.
        offset = max(w for row in by_parent for w, _ in row)
        for share, table in enumerate(tables):
            values = [row[(share >> p) & 1] for p, row in enumerate(by_parent)]
            table.append([(w - offset if log_space else exp(w - offset), c)
                          for w, c in values])
    return tables
