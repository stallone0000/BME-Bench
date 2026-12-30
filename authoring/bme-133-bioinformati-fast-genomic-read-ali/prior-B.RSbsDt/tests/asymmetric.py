"""Capture windows with a paralog substitution at a repeat boundary."""
import random
from diffuse import rc

def generate(index, stream, seed, count):
    rng = random.Random(seed + 3761*index + 1000000)
    def dna(n):
        return ''.join(rng.choices('ACGT', k=n))
    for panel in range(count):
        L = rng.randint(42,82)
        a = L-14
        mu = 2*L+50
        mix = rng.uniform(.2,.8)
        conv = [.08,.7]
        print(2,24,L,mu,8,mix,*conv,.003,.008,file=stream)
        def window(b,n):
            return dna(a-1)+'G'+b*n+'G'+dna(L-a-n-1)
        n = 3+panel%3
        m = 3+(panel%6)//2
        x,y = window('A',n),window('T',m)
        alt = x[:a+n-1]+'G'+x[a+n:]
        print(1,x+dna(50)+y,file=stream)
        print([.75,1.25,2][panel%3],rc(alt+dna(50)+y),file=stream)
        for q in range(24):
            h = int(rng.random()<mix)
            def read(s,end):
                s = ''.join('T' if b=='C' and rng.random()<conv[h] else b for b in s)
                if end and q%2:
                    s = s[:a]+'T'+s[a:]
                else:
                    s = s[:a]+s[a+1:]
                qual = [rng.randint(26,40) for _ in s]
                if not end:
                    qual[a+n-2] = 3+q%12
                return s,''.join(chr(v+33) for v in qual)
            r,u=read(x,0)
            s,v=read(y,1)
            print(r,u,rc(s),v[::-1],file=stream)
