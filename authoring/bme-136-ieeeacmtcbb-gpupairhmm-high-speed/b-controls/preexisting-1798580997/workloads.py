from random import Random

NAMES = ('short', 'lane_edges', 'full_tile', 'ambiguous', 'homopolymer',
         'mismatch', 'low_quality', 'persistent_gaps', 'alternating',
         'deletion_bias', 'insertion_bias', 'junction')
LENGTHS = ((1,2,3,4,5,7,8,9), (15,16,17,31,32,33), (125,127,128),
           (11,44,101), (63,64,65), (128,97), (21,75,119), (98,111),
           (37,82,127), (62,89,123), (59,88,124), (77,99,128))

def generate(stream):
    for regime, sizes in enumerate(LENGTHS):
        for panel in range(5):
            rng = Random(981327 + 100*regime + panel)
            def dna(n):
                letters = 'ACGTN' if regime == 3 else 'ACGT'
                return ''.join(rng.choices(letters, k=n))
            def fragment(n):
                if regime == 4:
                    return dna(8)+'A'*(n-16)+dna(8)
                if regime == 5:
                    return ''.join(rng.choices('CGT', k=n))
                return dna(n)
            if panel == 4:
                # Small forced cuts, duplicates and a partial last block.
                hap = ['AN','NN','AN','GTA',dna(5),dna(13)] + [dna(512) for _ in range(4)]
                if regime == 0:
                    hap = ['NN']
                sizes = (sizes[-1],)
            else:
                hap = []
                # Four independent sets of overlapping recombinant candidates.
                # The common tract admits multiple equivalent fragmentations.
                for group in range(4):
                    tract = dna(16)
                    left, right = [], []
                    for j in range(7):
                        for side in (left,right):
                            length = 179+8*j+panel*2+rng.randrange(2)
                            side.append(fragment(length-8))
                    edges = rng.sample([(x,y) for x in left for y in right],40)
                    hap.extend(x+tract+y for x,y in edges)
                rng.shuffle(hap)
            print(len(sizes),len(hap),file=stream)
            for i,m in enumerate(sizes):
                read = dna(m)
                if regime == 3 and i == 0: read = 'N'*m
                if regime == 4: read = 'A'*m
                if regime == 5: read = 'A'*m
                if regime == 11:
                    s = hap[i]
                    k = (len(s)-m)//2
                    read = s[k:k+m] if k>=0 else read
                qualities = []
                for channel,(lo,hi) in enumerate(((4,42),(5,44),(5,44),(1,16))):
                    def quality(k):
                        if regime == 5: return hi
                        if regime == 6: return lo
                        if regime == 7 and channel == 3: return lo
                        if regime == 8: return (lo,hi)[(k+channel)%2]
                        if regime in (9,10) and channel in (1,2):
                            return lo if channel == 11-regime else hi
                        return rng.randint(lo,hi)
                    qualities.append(''.join(chr(33+quality(k)) for k in range(m)))
                print(read,*qualities,file=stream)
            print(*hap,sep='\n',file=stream)
