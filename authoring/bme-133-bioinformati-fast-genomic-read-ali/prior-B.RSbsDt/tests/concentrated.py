import random

names = ['short', 'conversion', 'insert_tail', 'dropout', 'low_phred', 'paralogs',
         'long_gap', 'state_shift', 'long_reads', 'strand', 'repeat', 'mixed']

def rc(s):
    return s.translate(str.maketrans('ACGTN','TGCAN'))[::-1]

def generate(index, stream, seed, count):
    rng = random.Random(seed + 1987*index)
    pick = rng.choice
    dna = lambda n: ''.join(rng.choices('ACGT', k=n))
    for panel in range(count):
        mode = index if index!=11 else panel%11
        L = pick([40,48,56,64,72])
        if mode==0: L=32
        if mode==8: L=pick([96,120,144])
        mu = 2*L + 60
        sd = [1,12,33,5][panel%4]
        if mode==2: mu,sd=500,100
        mix = pick([.05,.25,.5,.75,.95])
        c = [0,.99] if mode==1 else [.04,.65]
        op = [.003,.009]
        if mode==7:
            c=[.25,.38]
            op=[.001,.025]
            if panel%2: op.reverse()
        if mode==8: op=[.001,.004]
        if mode==6: op=[.006,.014]
        k = 2+panel%2
        if mode==5: k=4
        if panel==0 and mode==5: k=12
        print(k,24,L,mu,sd,mix,*c,*op,file=stream)
        def window(end):
            s=dna(L)
            a=L-12
            run=([2,3,3,4,5,4,3,4] if mode!=10 else [4,5,6,4,5,6,4,5])[(panel+3*end)%8]
            if mode==5: run=4+end
            base=pick('AG' if mode==5 else 'AGT')
            return s[:a-1]+'C'+base*run+'C'+s[a+run+1:]
        left,right=window(0),window(1)
        for f in range(k):
            length=mu
            if f>1 and mode==2: length+=sd*pick([-2,-1,1,2,5])
            x,y=left,right
            if f and (f>=4 if mode==5 else (panel+f)%3==0):
                j=pick([4,6,9])
                y=y[:j]+dna(1)+y[j+1:]
            s=x+dna(length-2*L)+y
            print(1 if not f or mode==5 else pick([.4,.6,.8,1,1,1.5,2]),rc(s) if (f+panel)%2 else s,file=stream)
        for q in range(24):
            state=int(rng.random()<mix)
            rev = (mode==9 and q%2) or rng.random()<.15
            def read(s,d):
                s=''.join('T' if b=='C' and rng.random()<c[state] else b for b in s)
                a=L-12
                # Leave one internal seed intact. Vary gap ambiguity on both mates.
                if q<1 or (mode==6 and q%6==0):
                    size=pick([5,7,8])
                    s=s[:a]+dna(size)+s[a:] if (q+d)%2 else s[:a]+s[a+size:]
                elif q%12 < (5 if mode==10 else 8):
                    s=s[:a]+s[a+1:] if rng.randrange(2) else s[:a]+s[a]+s[a:]
                elif d==1 and q%12<10:
                    s=s[:a]+dna(1)+s[a:]
                bases=list(s)
                qual=[pick([27,31,36,42]) for _ in bases]
                if mode==4:
                    qual=[pick([12,15,18,22,30]) for _ in bases]
                if d==1 and (mode==3 or q%5==0):
                    for _ in range(5 if mode==3 else 2):
                        j=rng.randrange(len(s))
                        bases[j]='N'
                        qual[j]=3
                if d==1 and q%7==0:
                    bases[6]=dna(1)
                    qual[6]=pick([3,9,16])
                if d==0:
                    bases[0]=bases[15]='N'
                return ''.join(bases),''.join(chr(v+33) for v in qual)
            x,u=read(rc(right) if rev else left,0)
            y,v=read(rc(left) if rev else right,1)
            if index==5 and panel>0 and q%12 in (8,9):
                y,v="N"*len(y),"$"*len(y)
            print(x,u,rc(y),v[::-1],file=stream)
