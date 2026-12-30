import random
import sys

names = ['substitution', 'tandem', 'gc', 'homopolymer', 'interrupted',
         'masked', 'insertion', 'deletion', 'burst', 'tail', 'short', 'divergent']
N = 5

def panel(r, kind, replicate, out):
    alphabet = 'GGCCCGAT' if kind == 'gc' else 'ACGT'
    def dna(n):
        return ''.join(r.choices(alphabet,k=n))
    def snp(c):
        return r.choice('ACGT'.replace(c,''))
    length = 232+16*replicate+r.randrange(16)
    ref = dna(length)
    if kind in ('tandem','homopolymer','interrupted'):
        unit = {'tandem':'ACGTG','homopolymer':'A','interrupted':'GAT'}[kind]
        for p in range(16,length-32,41):
            run = (unit*25)[:24]
            if kind=='interrupted':
                run=run[:13]+dna(2)+run[15:]
            ref=ref[:p]+run+ref[p+24:]
    candidates=[]
    # Linked variant blocks with variable-length alleles on each flank.
    for group,frac in enumerate((0.41,0.47,0.53,0.59)):
        pivot=round(length*frac)+r.randrange(-4,5)
        def alleles(s,count):
            out=[]
            shift = (group if s == ref[:pivot-width] else (group*3+replicate)%4) * 2
            for offset in [-14 + shift + r.randrange(2)]*3 + [10 + shift + r.randrange(2)]*3:
                seq=list(s)
                for p in [1,6,len(seq)-1,len(seq)-3]+r.sample(range(len(seq)),3):
                    seq[p]=snp(seq[p])
                if kind=='masked':
                    seq[r.randrange(len(seq))]='N'
                u=len(s)//2
                seq=''.join(seq)
                out.append(seq[:u]+dna(max(0,offset))+seq[u+max(0,-offset):])
            return out
        width=45
        l=alleles(ref[:pivot-width],6)
        u=alleles(ref[pivot+width:],6)
        for x in l:
            for y in u:
                if r.random()<0.92:
                    candidates.append(x+ref[pivot-width:pivot+width]+y)
    r.shuffle(candidates)
    print(6,len(candidates),file=out)
    for j in range(6):
        m=r.choice((5,13,17,27,31,32,35)) if kind=='short' else (41,64,79,100,121,128)[j]-r.randrange(4)
        if j==5 and kind!='short': m=128
        h=r.choice(candidates)
        start=r.randrange(len(h)-m+1)
        seq=h[start:start+m]
        mid=m//2
        if kind=='insertion': seq=(seq[:mid]+dna(3+j)+seq[mid:])[:m]
        if kind=='deletion': seq=(seq[:mid]+h[start+mid+2+j:start+m+2+j]+dna(8))[:m]
        channels=[[] for _ in range(5)]
        for i,c in enumerate(seq):
            low=(kind=='tail' and i>=0.7*m) or (kind=='burst' and abs(i-mid)<9)
            if r.random()<(0.27 if low else 0.17 if kind=='divergent' else 0.024):
                c=snp(c)
            if kind=='masked' and r.random()<.07: c='N'
            q=r.randint(4,12) if low else r.randint(19,42)
            ins,dele=r.randint(22,44),r.randint(22,44)
            if abs(i-mid)<11:
                if kind in ('insertion','homopolymer','tandem'): ins=r.randint(5,15)
                if kind in ('deletion','interrupted','tandem'): dele=r.randint(5,15)
            gap=r.randint(1,6) if low or (i//9+j)%4==0 else r.randint(7,16)
            channels[0].append(c)
            for a,v in zip(channels[1:],(q,ins,dele,gap)):
                a.append(chr(v+33))
        print(*map(''.join,channels),file=out)
    print(*candidates,sep='\n',file=out)

if __name__=='__main__':
    with open(sys.argv[1],'w') as out:
        r=random.Random(int(sys.argv[2]))
        for name in names:
            for i in range(N):
                panel(r,name,i,out)
