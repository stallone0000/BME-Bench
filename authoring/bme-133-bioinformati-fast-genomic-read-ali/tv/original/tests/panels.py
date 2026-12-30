import random
import sys

names = ['short', 'converted', 'low_conversion', 'siblings', 'dropout', 'long_gap',
         'insert_tail', 'strand', 'repeats', 'noisy', 'state_switch', 'long']

def rc(s):
    return s.translate(str.maketrans('ACGTN','TGCAN'))[::-1]

def generate(k, out):
    r = random.Random(804175 + k*1537)
    dna = lambda n: ''.join(r.choices('ACGT',k=n))
    for p in range(20):
        L = r.randint(32,45) if k==0 else (144 if k==11 else r.randint(48,90))
        m = 12 if p==0 else (1 if p==1 else r.randint(3,6))
        mean = 2*L + r.randint(20,130)
        sd = r.randint(3,18)
        mix = r.choice([.05,.95]) if k==10 else r.uniform(.2,.8)
        conv = [[.85,1],[0,.06]][k-1] if k in (1,2) else [r.uniform(0,.2),r.uniform(.5,.98)]
        op = [.001,.04] if k==10 else [r.uniform(.002,.006),r.uniform(.007,.014)]
        if p%2:
            conv.reverse()
        print(m,48,L,mean,sd,mix,*conv,*op,file=out)
        refs=[]
        base=[dna(L),dna(L)]
        if k==8:
            for j in range(2):
                base[j]=base[j][:16]+r.choice('ACGT')*11+base[j][27:]
        for i in range(m):
            F=max(2*L,mean+sd*(r.choice([-5,0,5]) if k==6 else r.randint(-1,1)))
            ends=[]
            for x in base:
                y=list(x if i< (5 if k==3 else 3) else dna(L))
                if i and not (k==3 and i==1):
                    for a in r.sample(range(L),r.randint(1,3)):
                        y[a]=r.choice('ACGT'.replace(y[a],''))
                ends.append(''.join(y))
            s=ends[0]+dna(F-2*L)+ends[1]
            refs.append(s)
            print(r.choice([.1,10]) if k==6 else r.uniform(.6,2),s,file=out)
        for z in range(48):
            s=r.choice(refs[:3])
            if k==7 or r.randrange(2):
                s=rc(s)
            h=int(r.random()<mix)
            fields=[]
            mode=(z*17+p)%48
            for j,x in enumerate([s[:L],s[-L:]]):
                y=['T' if b=='C' and r.random()<conv[h] else b for b in x]
                # Protect one interior seed even under mate dropout.
                start=15 if j==0 else 1
                if mode<6 or (mode<13 and j==1) or (mode<22 and j==0):
                    a=r.randrange(start,L-9)
                    n=8 if k==5 or mode==0 else r.choice([1,1,2,3,5])
                    if r.randrange(2):
                        y[a:a]=dna(n)
                    else:
                        del y[a:a+n]
                q=[r.randint(24,42) for _ in y]
                for a in range(start,len(y)):
                    if r.random()<(.09 if k==9 else .025):
                        q[a]=r.randint(3,15)
                        if r.random()<.45:
                            y[a]=r.choice('ACGTN')
                if j and (mode<3 or (k==4 and mode<7)):
                    y=['N']*len(y)
                b=''.join(y)
                quality=''.join(chr(v+33) for v in q)
                fields.extend([rc(b) if j else b,quality[::-1] if j else quality])
            print(*fields,file=out)

if __name__=='__main__':
    generate(int(sys.argv[1]),sys.stdout)
