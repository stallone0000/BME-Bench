import random

names = 'short long conversion inverted low_quality sparse dense twins insert_tail unknown band_edge switching'.split()

def rc(x):
    return x.translate(str.maketrans('ACGT','TGCA'))[::-1]

def generate(k):
    rng=random.Random(3197107+7919*k)
    rand=rng.random
    pick=rng.choice
    dna=lambda n: ''.join(rng.choices('ACGT',k=n))
    for panel in range(20):
        L=pick(([32,35],[128,144])[k] if k<2 else [48,60,72,84])
        sd=1 if k==8 else pick([4,10,16,24])
        mean=2*L+5*sd if k!=1 else 960
        mix=pick([.05,.95]) if k==11 else rng.uniform(.2,.8)
        c=[.01,.9] if k in (2,3,11) else [.03,.48]
        if k==3: c.reverse()
        op=[.004,.012]
        if k==5: op=[.001,.006]
        if k==6: op=[.008,.019]
        if k==11: op=[.016,.002]
        if panel==0: c=[0,1]; op=[.001,.04]
        m=pick([2,3,4]) if panel else 12
        print(m,48,L,mean,sd,mix,*c,*op)
        ends=[]
        for j in range(2):
            w=list(dna(L))
            a=L//2
            size=pick([2,3,3,4,5])
            w[a:a+size]=[pick('AGT')]*size
            ends.append(''.join(w))
        fragments=[]
        for f in range(m):
            d=0 if not f or k==7 and panel%3==0 else pick([-5,-2,-1,0,1,2,5]) if k==8 else pick([-2,-1,0,1,2])
            F=min(1000,mean+sd*d)
            x=list(ends)
            if f and (k!=7 or panel%3 or f>1):
                for _ in range(pick([1,2,3])):
                    j=rng.randrange(2)
                    pos=rng.randrange(1,L-1)
                    x[j]=x[j][:pos]+pick('ACTT')+x[j][pos+1:]
            seq=x[0]+dna(F-2*L)+x[1]
            fragments.append(seq)
            print(1 if k==7 and panel%3==0 else pick([.1,.5,1,2,10]),seq)
        for i in range(48):
            seq=pick(fragments[:2])
            if rand()<.5: seq=rc(seq)
            h=int(rand()<mix)
            mode=rand()
            g=0 if mode<.21 else 1 if mode<.58 else 2
            first=rng.randrange(2)
            pair=[]
            for j,w in enumerate([seq[:L],seq[-L:]]):
                s=''.join('T' if b=='C' and rand()<c[h] else b for b in w)
                clean=s
                a=L//2
                if g==2 or (g and first==j):
                    z=rand()
                    length=8 if (k==10 and z<.32) or i==0 else pick([2,3,4,5]) if z<.22 else 1
                    if rand()<.5: s=s[:a]+s[a+length:]
                    else: s=s[:a]+(s[a]*length if length==1 else dna(length))+s[a:]
                q=[rng.randint(24,42) for _ in s]
                for b in range(13,len(s)):
                    if rand()<(.13 if k==4 else .026):
                        q[b]=rng.randint(3,14)
                        if rand()<.26: s=s[:b]+pick('ACGT')+s[b+1:]
                    if rand()<(.07 if k==9 else .005): s=s[:b]+'N'+s[b+1:]
                if i>=4 and i%4==0 and g==2 and j==0:
                    s=clean
                    q=[34]*L
                if i in (1,2) and j==1:
                    s='N'*(L+(1 if i==1 else 8))
                    q=[30]*len(s)
                if 3<=i<=6:
                    # A masked interval covers a one-base insertion on each end.
                    # Keep a seedable prefix and at least one terminal base.
                    width=min((12,14,18,20)[i-3],L-13)
                    s=w[:13]+'N'*width+w[12+width:]
                    q=[30]*len(s)
                qual=''.join(chr(v+33) for v in q)
                pair.extend([rc(s) if j else s,qual[::-1] if j else qual])
            print(*pair)

if __name__=='__main__':
    import sys
    generate(int(sys.argv[1]))
