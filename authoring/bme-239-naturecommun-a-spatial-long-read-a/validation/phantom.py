"""Synthetic mapped windows. Truth never goes to the inference worker."""
from random import Random
P='TACACGACGCTCTTCCGATCT'
L='TCTTCAGCGTTCCCGAGA'
DNA='ACGT'
COMP=str.maketrans(DNA,'TGCA')
# substitution insertion deletion, left censoring, endpoint loss, hotspot fraction, copy spectrum
REGIMES=[
 (.014,.020,.010,.17,.20,.30,0),
 (.023,.019,.012,.34,.25,.35,0),
 (.017,.035,.012,.18,.30,.50,1),
 (.017,.015,.030,.24,.18,.42,0),
 (.015,.020,.010,.45,.34,.30,1),
 (.027,.021,.018,.05,.26,.54,0),
 (.025,.025,.011,.26,.15,.62,2),
 (.017,.022,.017,.30,.43,.33,2),
 (.030,.016,.017,.29,.24,.46,1),
 (.022,.028,.019,.21,.31,.38,0),
 (.019,.022,.012,.38,.14,.50,2),
 (.023,.021,.023,.33,.39,.59,1)]
def panel(i,seed):
    r=Random(seed+7919*i)
    sub,ins,dele,clip,loss,hot,pattern=REGIMES[i]
    def seq(n):
        return ''.join(r.choices(DNA,k=n))
    def mutate(s,j):
        return s[:j]+r.choice(DNA.replace(s[j],''))+s[j+1:]
    spots=[]
    while len(spots)<96:
        a=seq(14)
        j,k=r.sample(range(14),2)
        b=mutate(a,j)
        c=mutate(r.choice([a,b]),k)
        if not set(spots).intersection((a,b,c)):
            spots.extend((a,b,c))
    r.shuffle(spots)
    # Different expression and amplification depths among capture locations.
    pool=r.choices(spots,weights=[r.uniform(.2,2)**2 for _ in spots],k=1200)
    obs=[]
    used=set()
    ref=[seq(1700) for _ in range(12)]
    scale=[.63,1,1.45]
    for b in pool:
        gene=0 if r.random()<hot else r.randrange(1,12)
        while True:
            u=seq(7)+''.join(r.choices('ACG',k=2))
            label=(gene,b,u)
            if label not in used:
                used.add(label)
                break
        copies=r.choice(((1,2,3,4,4,5,6,7),(1,1,2,2,3,4,6,8),(1,2,4,5,6,7,8,9))[pattern])
        extent=r.randint(370,1500)
        tag=P+b[:8]+L+b[8:]+u+'T'*30
        for _ in range(copies):
            end=max(255,extent+r.randint(-4,4)-(r.randrange(70,670) if r.random()<loss else 0))
            # Mapped exons on gene-local coordinates
            exons=[(0,170),(412,612),(910,910+end-370)] if end>395 else [(0,170),(412,412+end-170)]
            offset=r.randint(1,29) if r.random()<clip else 0
            rate=r.choice(scale)
            s=[]; q=[]
            for pos,x in enumerate(tag[offset:]):
                local=rate*(1.65 if pos<10 else 1)
                z=r.random()
                if z<dele*local:
                    continue
                if z<(dele+ins)*local:
                    s.append(r.choice(DNA))
                    q.append(r.randint(5,15))
                if (dele+ins)*local<=z<(dele+ins+sub)*local:
                    s.append(r.choice(DNA.replace(x,'')))
                    q.append(r.randint(5,16))
                else:
                    s.append(x)
                    q.append(r.randint(9,23))
            # Only instrument end windows are used. Distal sequence is incidental.
            s=''.join(s)+ref[gene][:end]
            q.extend([15]*end)
            if r.getrandbits(1):
                s=s.translate(COMP)[::-1]
                q.reverse()
            obs.append(((gene,exons,s[:120]+s[-120:],q[:120]+q[-120:]),label))
    r.shuffle(obs)
    x,y=zip(*obs)
    return spots,x,y
