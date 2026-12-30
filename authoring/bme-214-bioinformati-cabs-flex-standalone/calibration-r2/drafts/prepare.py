from pathlib import Path
p=Path('environment/pipeline.py')
s=p.read_text()
s=s[:s.index('def fractions')] + '''def capture(feed, affinity, recovery):
    def balance(log_a):
        return np.sum(feed / (1 + np.exp(-log_a) / affinity)) - recovery
    log_a = brentq(balance, -40., 40., xtol=1.e-14)
    free = feed / (1 + np.exp(log_a) * affinity)
    taken = feed / (1 + np.exp(-log_a) / affinity)
    return taken / taken.sum(), free / free.sum(), log_a


def fractions(weights, bias, contacts=None):
    """With contacts, resolve the pulse and chase. Without, run an untreated control."""
    p = weights / weights.sum()
    rows, activity, yields = [], [], []
    if contacts is None:
        feed = p
    else:
        n = (7 + np.sqrt(1 + 8 * contacts.shape[1])) / 2
        counts = contacts.sum(1)
        changes = counts[:,None] + counts - 2 * (contacts @ contacts.T)
        conductance = np.exp(-changes / (.65*n))
        protection = np.exp(-counts / n)
        feed = np.array([p, np.zeros_like(p)])
    for recovery, dwell in ((.35, .45), (.48, .90)):
        for s, affinity in enumerate(bias):
            if contacts is not None:
                probe = bias[(s+1) % len(bias)]
                rate = .8 * protection * probe / (1 + probe)
                labeled = feed[0] * (-np.expm1(-rate))
                feed[0] -= labeled
                feed[1] += labeled
                affinity = np.stack([affinity, 3. * np.sqrt(affinity)])
            bound, feed, a = capture(feed, affinity, recovery)
            activity.append(a)
            if contacts is None:
                rows.append(bound)
                continue
            totals = bound.sum(1)
            rows.extend(bound / totals[:,None])
            yields.append(totals[1])
            jump = dwell * conductance * p
            feed = feed * (1 - jump.sum(1)) + feed @ jump
    if contacts is None:
        return np.array(rows + [feed]), np.array(activity)
    totals = feed.sum(1)
    rows.extend(feed / totals[:,None])
    yields.append(totals[1])
    return np.array(rows), np.array(activity), np.array(yields)


''' + s[s.index('def analyze'):]
s=s.replace('q, activity = fractions(weights, bias[:, ids])','q, activity, tagged = fractions(weights, bias[:, ids], contacts[ids])').replace('contacts[ids], activity]', 'contacts[ids], activity, tagged]').replace('s = 2 * len(bias) + 1','b = 2 * len(bias) + 1\n    s = 2*b').replace('(s-1,)]','(b-1,), (b,)]')
p.write_text(s)
p=Path('tests/phantoms.py')
s=p.read_text().replace('496783492','2843571').replace('REPEATS = 64','REPEATS = 96')
s=s[:s.index('REGIMES =')] + '''REGIMES = [
    (1., 0, .55, 1., 1., 1.),
    (.95, 1, 1., 1., .95, .35),
    (1., 0, 1., 1.45, 1.08, 1.),
    (.97, 0, 1.3, .8, 1.1, 1.25),
]


''' +s[s.index('def sample'):]
s=s.replace('f = 180','f = 144').replace('3,60','3,48').replace('0,7,60','0,7,48').replace('np.exp(-strength*np.minimum(pen.mean(2).T,3))','np.exp(np.clip(strength*(.55-pen.mean(2).T),-8,4))')
p.write_text(s)
p=Path('tests/regimes.py')
s=p.read_text()
s=s[:s.index('REGIME_SPECS')] + '''from phantoms import sample, SEED, REPEATS

REGIME_SPECS = [
    dict(id=i, name=name) for i,name in enumerate(
        ('protected_core', 'overlapping_basins', 'population_skew', 'mobile_termini'))
]


''' +s[s.index('def random_proper_rotation'):]
s=s[:s.index('def generate_scored')] + '''def generate_scored_regime_case(regime_id, case_idx):
    case = sample(regime_id, case_idx, SEED)
    case['name'] = f'r{regime_id}_c{case_idx:03d}'
    return case


''' +s[s.index('def generate_direct'):]
p.write_text(s)
