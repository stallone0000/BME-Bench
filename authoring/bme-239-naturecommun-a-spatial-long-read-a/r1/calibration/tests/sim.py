"""Split-library spatial cDNA simulation."""
import numpy as np

PRIMER = "TACACGACGCTCTTCCGATCT"   # 21 bp
LINKER = "TCTTCAGCGTTCCCGAGA"      # 18 bp
TAIL = "T" * 30                    # 30 bp
BASES = np.array(list("ACGT"))
COMP_TRANS = str.maketrans("ACGT", "TGCA")
ALT_BASES = {
    "A": ("C", "G", "T"),
    "C": ("A", "G", "T"),
    "G": ("A", "C", "T"),
    "T": ("A", "C", "G"),
}


def revcomp(s: str) -> str:
    return s.translate(COMP_TRANS)[::-1]


def random_dna(rng: np.random.Generator, length: int) -> str:
    return "".join(BASES[rng.integers(0, 4, size=length)])


import random
from collections import Counter, defaultdict

# Fraction left-clipped by fraction, noise scale, short library coverage,
# short-only load, terminal shortening, abundance concentration, reverse fraction.
REGIMES = [
    ("wash",    (.16,.40,.82,.90), 1.00,.67,1.1,.20,False,.50),
    ("burst",   (.25,.72,.55,.75), 1.35,.70,1.4,.24,False,.50),
    ("dropout", (.20,.41,.65,.80),  .96,.43, .9,.17,False,.65),
    ("crowd",   (.26,.56,.67,.72), 1.05,.64,1.7,.28,True, .45),
    ("short",   (.19,.51,.70,.77), 1.08,.61,1.2,.55,False,.81),
    ("reload",  (.63,.18,.85,.44), 1.12,.72,2.2,.32,True, .31),
]
PANELS = 4
MOLECULES = 1200
DNA = 'ACGT'


def generate_panel(cfg, seed):
    _, clips, scale, coverage, load, trim, skew, reverse = cfg
    rng = random.Random(seed)
    pick, rand, integer = rng.choice, rng.random, rng.randint
    def dna(n):
        return ''.join(rng.choices(DNA, k=n))

    def sibling(s):
        i = rng.randrange(7)
        return s[:i] + pick(ALT_BASES[s[i]]) + s[i+1:]

    tags = []
    while len(tags) < 36:
        suffix = dna(6)
        for _ in range(3):
            # Within a suffix group, left sides include Hamming-one pairs.
            lead = dna(8)
            for t in [lead+suffix, sibling(lead)+suffix]:
                if t not in tags and len(tags) < 36:
                    tags.append(t)
    rng.shuffle(tags)
    genes = rng.sample(range(-90000, 90000), 8)
    refs = {g:dna(3400) for g in genes}

    def key():
        g = genes[0] if skew and rand() < .39 else pick(genes)
        tag = pick(tags[:6]) if skew and rand() < .57 else pick(tags)
        return g, tag, dna(7)+pick("ACG")+pick("ACG")

    molecules = dict.fromkeys(key() for _ in range(MOLECULES))
    while len(molecules) < MOLECULES:
        molecules[key()] = None
    catalog = defaultdict(Counter)
    def add_short(g, tag, u):
        catalog[g][tag,u] += pick([1,1,2,2,3,4,6,9])
        if rand() < .24:
            catalog[g][tag,sibling(u)] += 1
    for k in molecules:
        if rand() < coverage:
            add_short(*k)
    for _ in range(round(load * MOLECULES)):
        add_short(*key())
    short = {}
    for g, counts in catalog.items():
        entries = [(b,u,d) for (b,u),d in counts.items()]
        rng.shuffle(entries)
        short[g] = tuple(entries)

    batches = [[] for _ in clips]
    for k in molecules:
        g,b,u = k
        raw = PRIMER+b[:8]+LINKER+b[8:]+u+TAIL
        # Shared exon junctions, alternative inclusion and recurrent ends.
        left = 120 if rand() < .28 else integer(60,300)
        right = 2580 if rand() < .34 else integer(2290,2840)
        middle = pick([[], [(1050,1260)], [(1050,1260)], [(1350,1580)]])
        depth = pick([2,3,3,4,4,4,5,5,6,7])
        for epoch in rng.choices(range(4), k=depth):
            end = right + integer(-4,4)
            start = left + integer(-4,4)
            blocks = [(start,650)] + middle + [(1920,end)]
            if rand() < trim:
                if middle and rand() < .48:
                    blocks = blocks[1:]
                else:
                    blocks[0] = (start + integer(20,220),650)
            cut = pick([24,26,28,29,29,29,29]) if rand() < clips[epoch] else integer(0,17)
            err = scale * pick([.62,.88,1.,1.4])
            seq, q = [], []
            for i, base in enumerate(raw[cut:]):
                f = err * (1.7 if i < 13 else 1.55 if i+cut >= 62 else 1.)
                x = rand()
                if x < .017*f:
                    continue
                if x < .037*f:
                    seq.append(pick(DNA))
                    q.append(integer(5,15))
                if .037*f <= x < .066*f:
                    seq.append(pick(ALT_BASES[base]))
                    q.append(integer(5,16))
                else:
                    seq.append(base)
                    q.append(integer(9,23))
            # Plus-strand genomic blocks, tag at the transcript's 3' end.
            ins = revcomp(''.join(refs[g][s:e] for s,e in blocks))
            s = ''.join(seq)+ins
            q.extend([15]*len(ins))
            s,q = s[:120]+s[-120:], q[:120]+q[-120:]
            if rand() < reverse:
                s,q = revcomp(s),q[::-1]
            batches[epoch].append(((g,blocks,s,q),k))
    truth, waves = [], []
    for batch in batches:
        rng.shuffle(batch)
        waves.append([r for r,_ in batch])
        truth.extend(k for _,k in batch)
    assert all(waves) and len(truth) <= 12000
    return tags, short, waves, truth
