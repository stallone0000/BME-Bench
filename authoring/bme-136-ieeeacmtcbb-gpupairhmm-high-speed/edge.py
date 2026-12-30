from random import Random
rng=Random(907)
def seq(n): return ''.join(rng.choices('ACGTN',k=n))
for n in [2,3,4,31,32,129,241,512]:
    print(8,9)
    for m in [1,2,4,5,31,65,127,128]:
        print(seq(m), *[''.join(chr(rng.choice([a,b])+33) for _ in range(m)) for a,b in [(4,42),(5,44),(5,44),(1,16)]])
    h=seq(n)
    print(h,h,*[seq(n) for _ in range(7)],sep='\n')
