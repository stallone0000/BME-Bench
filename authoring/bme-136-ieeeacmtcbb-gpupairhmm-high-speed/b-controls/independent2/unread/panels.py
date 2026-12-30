import random
names='minimal lane_edges wildcard low_signal indel_bursts asymmetric periodic duplicates long_reads gc_shift drift max_panel'.split()
def generate(k,j):
    rng=random.Random(285613+101*k+j)
    def seq(n):
        alphabet=['ACGT','ACGT','ACGTNNN','ACGT','ACT','AGCT','AT','ACGT','CGT','CCCCGGGAT','ACGTN','ACGT'][k]
        return ''.join(rng.choices(alphabet,k=n))
    if k==0 and j==0:
        return ['N % & M "'],['AN']
    center=[162,185,176,152,180,201,218,213,225,197,153,222][k]+j
    # Four linked haplotype families. Within each, short indels flank
    # a conserved tract whose position differs between families.
    h=[]
    bands=[list(range(7)) for _ in range(4)]
    moved=rng.randrange(7)
    bands[0].remove(moved)
    bands[3].append(moved)
    # Spread the indel sizes across nearby integer lengths, diffusing
    # rounding error over the panel to keep short and long loci comparable.
    lengths=[[] for _ in bands]
    for i in range(7):
        owners=[g for g,b in enumerate(bands) for x in b if x==i]
        rng.shuffle(owners)
        spread=round((i+1)*center*.022)-round(i*center*.022)
        for rank,g in enumerate(owners):
            gap=(spread+rank)//3 if rank<3 else 0
            if rank==0: gap=max(0,gap-1)
            if rank==2: gap+=1
            lengths[g].append((center+round(center*((i-3)*.027+.0055))-gap,i))
    tilt=rng.choice([-1,1])
    for group,sizes in enumerate(lengths):
        count=len(sizes)
        width=2*rng.randint(center//25,center//12)
        tract=seq(width)
        if k==6:tract=('AT'*width)[:width]
        if k==3:tract=tract.replace('A','C')
        def alleles(side):
            ref=seq(center+center//8)
            if k==3:ref=ref.replace('A','C')
            if k==9:ref='G'*(center//2)+ref[center//2:]
            out=[]
            for length,band in sizes:
                n=length-width//2+tilt*(1-2*side)*round((band-3)*center*.004)
                s=list(ref[:n])
                for p in rng.sample(range(n),5):
                    s[p]=rng.choice('CGT' if k==3 else 'ACGT')
                s[-6:]=seq(6).replace('A','C') if k==3 else seq(6)
                out.append(''.join(reversed(s) if side else s))
            return out
        left,right=alleles(0),alleles(1)
        # A spanning cycle plus sampled recombinants keeps rare alleles.
        order=list(range(count))
        rng.shuffle(order)
        edges={(i,order[(i+d)%count]) for i in range(count) for d in range(2)}
        extra=[(i,b) for i in range(count) for b in range(count) if (i,b) not in edges]
        size=(30,38,40,52)[group]-(4 if k==7 else 0)
        edges.update(rng.sample(extra,size-len(edges)))
        h.extend(left[i]+tract+right[b] for i,b in sorted(edges))
    if k==7:h.extend(rng.sample(h,16))
    rng.shuffle(h)
    lens=[[1,2,3,5],[4,5,31,32,33],[9,63,65],[101,128],[48,93,117],[34,78],[17,67],[23,57],[125,126,127,128],[61,95],[37,80,113],[1,4,8,32,64,96,127,128]][k]
    reads=[]
    for l,m in enumerate(lens):
        s=seq(m) if l%2 else h[l][center-m//2:][:m]
        if k in (4,5) and l%2==0:
            mid=m//2
            if k==4:s=(s[:mid]+seq(5)+s[mid:])[:m]
            else:s=s[:mid]+s[mid+4:]+seq(4)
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
