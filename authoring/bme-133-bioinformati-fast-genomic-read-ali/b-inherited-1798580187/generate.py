"""Synthetic paired capture libraries. No external data."""
import random
from pathlib import Path
import sys

DNA = "ACGT"
def rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

# span, copies, GC, divergence, conversion states, gap scale, insert sigma, artifact
settings = [
    (94, 4,.48,.013,.20,.85,.009,15, "cycle"),
    (105,5,.64,.018,.10,.72,.008,22, "GC"),
    (87, 5,.36,.017,.34,.91,.010,10, "AT"),
    (96, 6,.47,.012,.04,.42,.007,24, "tandem"),
    (107,4,.49,.011,.48,.94,.010,17, "conversion"),
    (98, 5,.50,.019,.15,.82,.008,12, "dropout"),
    (94, 4,.45,.015,.01,.05,.009,18, "native"),
    (101,5,.54,.017,.26,.75,.007,20, "stutter"),
    (90, 6,.50,.021,.15,.85,.011, 7, "tight"),
    (96, 4,.46,.014,.17,.80,.008,23, "long"),
    (103,5,.54,.018,.11,.91,.008,18, "inverted"),
    (99, 5,.50,.012,.22,.72,.009,19, "burst"),
]

def library(rng, setting, pairs=24):
    span,copies,gc,div,c0,c1,gap,sd,mode=setting
    mid=82
    def dna(n):
        return ''.join(rng.choices(DNA,[1-gc,gc,gc,1-gc],k=n))
    def change(c):
        return rng.choice(DNA.replace(c,""))
    ends=[]
    for j in range(2):
        x=dna(span)
        if mode in ("tandem","stutter"):
            k=rng.randint(1,4)
            start=rng.randrange(14,span-40)
            x=x[:start]+dna(k)*(24//k)+x[start+24:]
        ends.append(x)
    pool=[]
    for i in range(copies):
        seq=[]
        for s in ends:
            y=''.join(change(c) if rng.random()<div else c for c in s)
            if rng.random()<.2:
                k=rng.randint(1,4)
                t=rng.randint(12,span-32)
                y=y[:t]+dna(k)+y[t:-k]
            seq.append(y)
        f=seq[0]+dna(mid+round(max(-2.5,min(2.5,rng.gauss(0,1)))*sd))+seq[1]
        if mode=="inverted" and i%2: f=rc(f)
        pool.append((round(rng.uniform(.6,1.6),3),f))
    mix=round(rng.uniform(.25,.75),3)
    yield (copies,pairs,span,2*span+mid,sd,mix,c0,c1,gap*.65,gap*1.6)
    yield from pool
    for index in range(pairs):
        f=rng.choice(pool)[1]
        if rng.getrandbits(1): f=rc(f)
        conv=c1 if rng.random()<mix else c0
        reads=[]
        # Variable error load and end-specific artifacts within each panel.
        for side,s in enumerate([f[:span],f[-span:]]):
            s=''.join('T' if c=='C' and rng.random()<conv else c for c in s)
            edits=rng.choices([0,1,2,3],[38,35,18,9])[0]
            if mode=="dropout" and side: edits+=1
            for _ in range(edits):
                k=rng.choices([1,2,3,4,5,6],[62,19,8,5,4,2])[0]
                if mode=="long" and rng.random()<.32: k=rng.randint(4,8)
                t=rng.randint(5,len(s)-12)
                ins=rng.getrandbits(1)
                if ins and len(s)+k<=span+8:
                    patch=s[t-k:t] if mode=="stutter" and t>=k else dna(k)
                    s=s[:t]+patch+s[t:]
                elif not ins and len(s)-k>=span-8:
                    s=s[:t]+s[t+k:]
            bases=[]
            quality=[]
            start=rng.randrange(len(s)-16)
            for i,c in enumerate(s):
                cycle=i if not side else len(s)-1-i
                q=rng.randint(24,37)-(10 if cycle>.82*span else 0)
                if (mode=="burst" or index%5==0) and start<=i<start+12: q=rng.randint(6,13)
                if mode=="dropout" and side and start<=i<start+8: c="N"
                if c!="N" and rng.random()<10**(-q/10): c=change(c)
                bases.append(c)
                quality.append(chr(q+33))
            a,b=''.join(bases),''.join(quality)
            reads.extend((rc(a),b[::-1]) if side else (a,b))
        yield reads

def generate(directory,seeds):
    for regime in range(len(settings)):
        with (Path(directory)/f"panel{regime:02}").open("w") as out:
            for replicate,seed in enumerate(seeds):
                # Reciprocal transitions between intermittent end loss and
                # repeat stutter. Each run includes both high-variance phases.
                i = 12-regime if replicate%2 and regime in (5,7) else regime
                rng=random.Random(seed*100+i)
                epochs=[i]*10 if i not in (3,5,7) else [i]*4+[9,4,11,8,1,10]
                epochs += [3,5,7,7,3,5,2,11,8,9]
                roll=3*i % len(epochs)
                for mode in epochs[roll:]+epochs[:roll]:
                    for line in library(rng,settings[mode]):
                        print(*line,file=out)
if __name__=="__main__":
    generate(sys.argv[1],list(map(int,sys.argv[2:])))
