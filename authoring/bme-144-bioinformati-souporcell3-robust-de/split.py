from pathlib import Path
p=Path('tests/hidden_suite.py')
s=p.read_text().replace('918273645','126390481').replace('generate_lane(self, lane_num)','generate_lane(self, lane_num, retained)')
s=s.replace('spec.read_cov_prob * lane_cov_scale','spec.read_cov_prob * lane_cov_scale * 0.84')
def splice(start,stop,t):
    global s
    i=s.index(start,s.index('    def generate_lane'))
    j=s.index(stop,i)
    s=s[:i]+t+s[j:]
splice('        m_doub = round','        s_donors =', '''        if lane_num > 1:
            keep = np.zeros(w, dtype=bool)
            keep[retained] = True
            assert keep.sum() == 2*w//3
            d[:, np.flatnonzero(~keep)] = 0
            for i in np.flatnonzero((d[:, :w] > 0).sum(1) < 12):
                missing = 12 - np.count_nonzero(d[i, :w])
                d[i, rng.choice(np.flatnonzero(keep & (d[i, :w] == 0)), missing, replace=False)] = 1
        assert m % 10 == 0
        droplets = m // 2
        m_doub = round(droplets * prior)
        m_sing = droplets - m_doub
''')
splice('        x = np.empty','        b_read =', '''        primary, secondary = split_expression(rng, g_panel, h_panel, s_donors, d_pairs, d_orient, minor)
        x, identity = load_libraries(rng, primary, secondary)
''')
splice('        is_doublet = np.zeros','        assert ((alt.astype', '''        is_doublet = identity >= m_sing
        true_singlet_donor = np.full(m, -1, dtype=np.int64)
        true_singlet_donor[~is_doublet] = s_donors[identity[~is_doublet]]
        true_doublet_pair = np.full((m, 2), -1, dtype=np.int64)
        true_doublet_pair[is_doublet] = d_pairs[identity[is_doublet] - m_sing]

''')
splice('    m_doub = round(m * prior)','    m_sing =', '    m_doub = round(m // 2 * prior)\n')
s=s.replace('    m_sing = m - m_doub','    m_sing = m // 2 - m_doub')
splice('    x_r = np.empty','    b_read = rho_r', '''    x_r, _ = load_libraries(rng, *split_expression(rng, g_r, h_r, s_d, dp, orient, minor))
''')
s=s.replace('    perm_r = rng.permutation(m)\n','').replace('alt_r[perm_r]','alt_r').replace('ref_r[perm_r]','ref_r')
s=s.replace('class ExperimentSession:', '''def split_expression(rng, geno, het, singles, pairs, orient, minor):
    def draw(donors):
        return _expressed_fraction(geno[donors], het, rng.integers(0, 2, len(donors)))

    sing = draw(singles)
    a, b = draw(pairs[:, 0]), draw(pairs[:, 1])
    share = np.where(orient == 0, minor, 1-minor)[:, None]
    return (np.vstack((sing, share*a + (1-share)*b)),
            np.vstack((sing, (1-share)*a + share*b)))


def load_libraries(rng, primary, secondary):
    # A partial barcode is shared by five droplets. The sublibraries sort independently.
    src = rng.permutation(len(primary)).reshape(-1, 5)
    dst = rng.permuted(src, axis=1)
    identity = np.hstack((src, dst)).ravel()
    x = np.concatenate((primary[src], secondary[dst]), axis=1)
    return x.reshape(len(identity), -1), identity


class ExperimentSession:''')
p.write_text(s)
