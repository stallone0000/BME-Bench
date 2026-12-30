import numpy as np
from tokenizers import KmersTokenizer
from model import make_panel

# GC on each side, repeat length, gap count, mask layout, interval layout
SETTINGS = [
    (.22,.66,0,0,0,0), (.81,.25,0,2,1,1), (.46,.49,6,1,2,2),
    (.68,.71,13,0,3,1), (.30,.29,24,3,0,2), (.45,.70,0,6,1,0),
    (.56,.34,17,2,2,1), (.51,.48,0,1,3,2), (.71,.31,9,4,0,1),
    (.25,.53,32,2,1,2), (.57,.77,5,3,2,0), (.39,.42,19,1,3,0)
]


def generate(seed, r, j):
    left, right, period, gaps, layout, tracks = SETTINGS[r]
    g = np.random.default_rng([seed, r, j])
    n = 504 + 12 * (j % 4)
    gc = np.where(np.arange(n) < g.integers(150, 350), left, right)
    s = np.array(list("ATCG"))[2*(g.random(n) < gc).astype(int) + g.integers(2, size=n)]
    if period:
        i = g.integers(50, 180)
        length = g.integers(150, 290)
        s[i:i+length] = np.resize(s[i:i+period], length)
    s[g.choice(n, gaps, replace=False)] = 'N'
    dna = ''.join(s)
    tokens = KmersTokenizer().tokenize(dna)[0]
    valid = np.array([i for i, tok in enumerate(tokens) if len(tok) == 6])
    masks = []
    for b in range(3):
        start = g.integers(len(valid))
        idx = np.roll(valid, -start)
        sel = [g.choice(valid, 12, replace=False), idx[:12], idx[:36:3],
               np.r_[idx[:6], idx[32:38]]][layout]
        masks.append(sel.tolist())
    intervals = []
    for h in range(4):
        stride = n // 4
        width = int(g.integers(56, 102))
        lo = h*stride + [int(g.integers(stride-width)), 0, (stride-width)//2][tracks]
        intervals.append((lo, lo+width))
    return make_panel(int(g.integers(2**31)), dna, masks, intervals, 30)
