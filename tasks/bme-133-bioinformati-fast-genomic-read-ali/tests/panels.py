import random

names = ['short', 'converted', 'insert-tail', 'missing', 'long', 'repeats',
         'mixed', 'reversed', 'twins', 'noisy', 'band-edge', 'state-shift']

def rc(s):
    return s.translate(str.maketrans('ACGTN','TGCAN'))[::-1]

def generate(k):
    r = random.Random(908172 + k*119)
    def dna(n):
        return ''.join(r.choices('ACGT', k=n))
    order = list(range(40))
    r.shuffle(order)
    for p in order:
        repeat = p < [13,14,14,12,13,18,15,13,14,12,14,15][k]
        twin = (p*7)%40 < [10,12,12,10,10,9,14,13,24,11,12,15][k]
        L = r.choice([[32,36],[49,68],[48,54],[40,52],[132,144],[42,64],
                      [47,71],[38,59],[48,66],[38,55],[48,64],[42,79]][k])
        conv = [(0,.1),(.76,1),(.02,.6),(0,.9),(.01,.21),(.03,.7),
                (.32,.64),(.98,.01),(.25,.75),(.03,.4),(0,1),(.04,.94)][k]
        mix = r.choice([.05,.95] if k in (7,11) else [.28,.52,.77])
        op = (.001,.004) if k==4 else ((.005,.04) if k==11 else (.002,.009))
        size = r.choice([4,5,6] if k in (5,6) else [3,4,5])
        pos = L//2
        def window():
            s = dna(L)
            if repeat:
                b = r.choice('ACGT')
                a,c = r.sample('ACGT'.replace(b,''),2)
                s = s[:pos-1]+a+b*size+c+s[pos+size+1:]
            return s
        x,y = window(),window()
        sd = 100 if k==2 else 8
        F = 1000 if k==2 else 2*L+r.choice([0,12,35])
        mean = 500 if k==2 else F
        seq = x+dna(F-2*L)+y
        fragments = [(1,seq)]
        if twin:
            fragments.append((r.choice([.1,.35,1,2,10]),rc(seq)))
        if repeat:
            z = seq[:pos-1]+seq[pos]+seq[pos:]
            fragments.append((r.choice([.3,1,1.8]),z))
        elif p%3:
            z = seq[:pos]+r.choice('ACGT'.replace(x[pos],''))+seq[pos+1:]
            fragments.append((1,z))
        if p==39:
            while len(fragments)<12:
                fragments.append((.1,dna(F)))
        r.shuffle(fragments)
        yield ' '.join(map(str,[len(fragments),24,L,mean,sd,mix,*conv,*op]))
        for w,s in fragments:
            yield f'{w} {rc(s) if r.randrange(2) else s}'
        for i in range(24):
            state = int(r.random()<mix)
            ends = []
            for j,s in enumerate([x,y]):
                delta = 0
                if p<21 or (25<=p<32 and j==i%2):
                    delta = r.choice([-1,1])
                elif 21<=p<25:
                    delta = r.choice([-8,-4,4,8] if k==10 else [-3,-2,2,3])
                if delta:
                    at = pos+1 if repeat else r.randint(13,L-10)
                    if delta>0:
                        s=s[:at]+(s[at] if repeat else dna(delta))+s[at:]
                    else:
                        s=s[:at]+s[at-delta:]
                s=''.join('T' if b=='C' and r.random()<conv[state] else b for b in s)
                q=[r.randint(19 if k==9 else 29,42) for _ in s]
                if i%4==0 and i and j==1:
                    h=r.randrange(len(s))
                    q[h]=3
                    s=s[:h]+r.choice('ACGTN')+s[h+1:]
                if j==0 and i==0 and (k==3 or p%10==0):
                    s='N'*len(s)
                qual=''.join(chr(v+33) for v in q)
                ends.extend([s,qual] if not j else [rc(s),qual[::-1]])
            yield ' '.join(ends)
