import random

names = 'lane_edges short_reads ambiguous homopolymer low_quality insertions deletions discordant tandem alternating sparse_N long_reads'.split()


def panel(k, p):
    g = random.Random(308931 + 173*k + p)
    def dna(n):
        return ''.join(g.choices('ACGT', k=n))

    h = []
    # Related recombinants have shared junction tracts of different widths.
    for z in range(3):
        mid = [86, 128, 154, 185, 213][p] + 7*z
        span = round(mid*.104)
        tract = dna(g.randint(5, 15))
        offset = g.randrange(len(tract)+1)
        def arms(left):
            result = []
            template = dna(mid+span+10)
            for j in range(8):
                n = mid + (j//4)*span + g.randint(0,1)
                if p==4 and z==2 and j>=4: n=256
                n -= offset if left else len(tract)-offset
                s = list(template[:n])
                if k == 3:
                    s = list('A'*n)
                if k == 8:
                    s = list(('ACG'*n)[:n])
                if k == 7:
                    s = list('C'*n)
                for _ in range(1+n//15):
                    s[g.randrange(n)] = g.choice('ACGTN' if k in (2,10) else 'ACGT')
                s[-1] = 'GTAC'[j%4]
                if k == 2:
                    s[n//2] = 'N'
                result.append(''.join(s[::1 if left else -1]))
            return result
        a,b = arms(True), arms(False)
        edges = [(i,j) for i in range(8) for j in range(8)]
        g.shuffle(edges)
        h += [a[i]+tract+b[j] for i,j in edges[:[46,47,48,45,53][p]]]
    h.append(h[0])
    if p == 0:
        h += ['AN','GTC']
    g.shuffle(h)
    reads = []
    sizes = ([1,3,4,5,31,32,33,65], [2,7,8,9], [37,76,99], [48,73],
             [89,114], [59,113], [63,97], [128], [44,80], [67,100],
             [55,91,121], [125,126,127,128])[k]
    for m in sizes:
        s = g.choice([x for x in h if len(x)>=m])
        start = g.randrange(len(s)-m+1)
        r = s[start:start+m]
        if k == 2: r = ''.join(g.choice([x,'N']) for x in r)
        if k == 5: r = (r[:18]+dna(12)+r[18:])[:m]
        if k == 6: r = (r[:17]+r[31:]+dna(14))
        if k == 7: r = 'A'*m
        if k == 4: r = dna(m)
        def qual(lo,hi,j):
            def value(i):
                if k == 9: return (lo,hi)[(i+j)%2]
                if k == 7: return hi
                if k == 4 or (k in (5,6) and j in (k-4,3) and 14<=i<=36): return lo
                return g.randint(lo,hi)
            return ''.join(chr(33+value(i)) for i in range(m))
        reads.append([r,qual(4,42,0),qual(5,44,1),qual(5,44,2),qual(1,16,3)])
    assert all(2<=len(x)<=512 for x in h) and len(h)<=160
    return reads,h
