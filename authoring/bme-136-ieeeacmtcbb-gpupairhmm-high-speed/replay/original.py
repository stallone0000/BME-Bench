import random
names='minimal lane_edges wildcard low_signal indel_bursts asymmetric periodic duplicates long_reads gc_shift drift max_panel'.split()
def generate(k,j):
    rng=random.Random(734113+101*k+j)
    def seq(n):
        alphabet=['ACGT','ACGT','ACGTNNN','ACGT','ACT','AGCT','AT','ACGT','CGT','CCCCGGGAT','ACGTN','ACGT'][k]
        return ''.join(rng.choices(alphabet,k=n))
    if k==0 and j==0:
        return ['N % & M "'],['AN']
    center=[83,107,129,152,180,201,225,233,233,197,153,233][k]+j
    def pool(side):
        arr=[]
        for d in (-8,-5,-2,2,5,8):
            for _ in range(4):
                n=center+round(center*d/100)
                s=seq(n)
                if k==6:s='AT'*(n//3)+s[2*(n//3):]
                if k==3:s='C'*n if not arr else s.replace('A','C')
                if k==9:s='G'*(n//2)+s[n//2:]
                arr.append(s[::-1] if side else s)
        rng.shuffle(arr)
        return arr
    a,b=pool(0),pool(1)
    pairs=[(i,(i+d)%24) for d in rng.sample(range(24),6) for i in range(24)]
    pairs+=rng.sample(sorted(set((u,v) for u in range(24) for v in range(24))-set(pairs)),16)
    h=[a[u]+b[v] for u,v in pairs]
    if k==7:h[-16:]=h[:16]
    rng.shuffle(h)
    lens=[[1,2,3,5],[4,5,31,32,33],[9,63,65],[101,128],[48,93,117],[34,78],[17,67],[23,57],[125,126,127,128],[61,95],[37,80,113],[1,4,8,32,64,96,127,128]][k]
    reads=[]
    for l,m in enumerate(lens):
        s=seq(m) if l%2 else h[l][center-m//2:][:m]
        if k==3:s='A'*m
        if k==2 and l==0:s='N'*m
        def q(t,lo,hi):
            def val(i):
                if k==3:return hi
                if k==4:return lo if i//9%2 else hi
                if k==5:return hi if (t+l)%2 else lo
                if k==10:return lo+i*(hi-lo)//(m-1)
                return rng.randint(lo,hi)
            return ''.join(chr(33+val(i)) for i in range(m))
        reads.append(' '.join([s,q(0,4,42),q(1,5,44),q(2,5,44),q(3,1,16)]))
    return reads,h
