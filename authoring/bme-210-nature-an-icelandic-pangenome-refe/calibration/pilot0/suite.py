"""Deterministic synthetic capture panels. Only observable strings reach the mapper."""
import numpy as np
import random

# loci, alleles, pairs per locus per member, read cycles, insert, sd,
# gap rate, polymorphic sites, indel fraction, private sites, Phred level, GC fraction
REGIMES = [
    (4,8,13,86,235,25,.04,15,.10,1,27,.47),
    (5,8,12,78,210,14,.07,18,.25,0,25,.55),
    (5,8,15,92,285,42,.09,14,.15,1,22,.38),
    (4,9,10,87,215,19,.03,19,.04,0,29,.61),
    (6,7,12,74,242,26,.08,17,.09,1,23,.51),
    (4,8,16,94,320,36,.06,12,.20,0,25,.44),
    (5,9,11,80,230,11,.11,16,.30,1,24,.66),
    (6,8,14,89,218,20,.03,15,.06,0,28,.40),
    (5,7,10,95,260,32,.10,14,.18,1,22,.54),
    (4,9,13,76,287,48,.05,17,.13,0,26,.45),
    (5,8,15,83,245,22,.08,13,.27,1,24,.34),
    (6,8,11,88,298,24,.06,16,.15,0,23,.58),
]
BASES=b'ACGT'
RC=bytes.maketrans(BASES,b'TGCA')


def make_panel(r, loci, h, sites, indel, private, gc):
    backbone = bytes(r.choices(BASES, [1-gc,gc,gc,1-gc], k=620))
    positions = sorted(r.sample(range(42,580,9),sites+private*loci))
    r.shuffle(positions)
    variants = {}
    for p in positions:
        if r.random()<indel:
            n=r.randint(1,5)
            variants[p]=(n,b'') if r.randrange(2) else (0,backbone[p-n:p])
        else:
            variants[p]=(1,bytes([r.choice(BASES.replace(backbone[p:p+1],b''))]))
    paths=[]
    freq=[]
    # Shared conversion tracts, mosaic phase and occasional fixed differences.
    for j in range(loci):
        weights = [1./(i+1)**.85 for i in range(h)]
        r.shuffle(weights)
        freq.extend(w/sum(weights) for w in weights)
        rates=[r.choice([.12,.28,.5,.72,.88]) for _ in range(sites)]
        seen=set()
        while len(seen)<h:
            changes=[p for p,b in zip(positions,rates) if r.random()<b]
            if private:
                changes.append(positions[sites+j])
            seq=backbone
            for p in sorted(changes,reverse=True):
                n,rep=variants[p]
                seq=seq[:p]+rep+seq[p+n:]
            if seq not in seen:
                seen.add(seq)
                paths.append(seq)
    return paths, np.array(freq).reshape(loci,h)


def observe(r, seq, m, gap):
    # One optional single-base instrument indel, start/end fixed on fragment.
    if r.random()<gap:
        if r.randrange(2):
            p=r.randrange(1,m-1)
            return seq[:p]+bytes([r.choice(BASES)])+seq[p:m-1]
        p=r.randrange(1,m)
        return seq[:p]+seq[p+1:m+1]
    return seq[:m]


def family(seed, regime):
    r=random.Random(seed)
    rng=np.random.default_rng(seed)
    L,H,d,m,mu,sd,gap,sites,indel,private,q,gc=regime
    paths,freq=make_panel(r,L,H,sites,indel,private,gc)
    n=3*d*L
    data=[f'{L} {H} {n} {mu} {sd} {gap}']
    data.extend(f'{f:.17g} {seq.decode()}' for f,seq in zip(freq.flat,paths))
    copies=np.array([r.choices(range(H),f,k=4) for f in freq]).T
    genotypes=copies[[[0,1],[2,3],[0,2]]]
    who=np.repeat(np.arange(3),d*L)
    loci=rng.integers(L,size=n)
    true=loci*H+genotypes[who,rng.integers(2,size=n),loci]
    reads=[]
    for z in true:
        path=paths[z]
        while True:
            span=round(r.gauss(mu,sd))
            if 2*m+2<=span<=len(path):
                break
        start=r.randrange(len(path)-span+1)
        fragment=path[start:start+span]
        reads.append(observe(r,fragment,m,gap))
        reads.append(observe(r,fragment[::-1].translate(RC),m,gap))
    qual=rng.integers(q-3,q+7,(2*n,m))
    qual[:,-16:]-=np.arange(16)//2
    qual[rng.random(qual.shape)<.035]=10
    errors=np.flatnonzero(rng.random(qual.shape)<10.**(-qual/10.))
    bases=np.frombuffer(b''.join(reads),np.uint8).copy()
    alphabet=np.frombuffer(BASES,np.uint8)
    bases[errors]=alphabet[(np.searchsorted(alphabet,bases[errors])+rng.integers(1,4,len(errors)))%4]
    b=bases.tobytes().decode()
    qs=(qual+33).astype(np.uint8).tobytes().decode()
    for i,w in enumerate(who):
        k=2*i*m
        data.append(f'{w} {b[k:k+m]} {qs[k:k+m]} {b[k+m:k+2*m]} {qs[k+m:k+2*m]}')
    return '\n'.join(data), (freq,copies,true)


def batch(seed, index, count):
    content=[str(count)]
    truth=[]
    for i in range(count):
        block,t=family(seed+index*100000+i,REGIMES[index])
        content.append(block)
        truth.append(t)
    return ('\n'.join(content)+'\n').encode(),truth
