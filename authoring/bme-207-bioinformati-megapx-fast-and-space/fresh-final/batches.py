"""Deterministic synthetic protein families and peptide batches."""
import random

AA = "ACDEFGHIKLMNPQRSTVWY"
WEIGHTS = [83,14,54,67,39,71,23,59,58,97,24,41,47,40,55,66,53,68,11,29]

# modules, module sharing, length scale, substitutions,
# terminal loss, private domains, noise, score loss, short peptide fraction
CASES = [
    (620, 4, 55, .003, .24, 1, .15, 4, .22),
    (580, 5, 44, .003, .30, 2, .24, 4, .42),
    (740, 3, 50, .002, .18, 2, .30, 5, .30),
    (650, 4, 54, .004, .16, 1, .18, 4, .20),
    (690, 5, 46, .003, .26, 2, .30, 4, .48),
    (590, 3, 56, .003, .24, 1, .11, 5, .24),
    (670, 4, 48, .003, .42, 1, .23, 4, .31),
    (630, 4, 55, .002, .27, 2, .16, 4, .52),
    (680, 5, 44, .004, .19, 1, .29, 5, .37),
    (630, 4, 53, .004, .28, 1, .24, 4, .31),
    (720, 3, 54, .003, .23, 1, .21, 4, .23),
    (620, 4, 51, .003, .21, 2, .32, 5, .38),
]

def generate(case, seed):
    modules, sharing, scale, rate, trim, extra, noise, loss, short = CASES[case]
    r = random.Random(seed * 10003 + case)
    def fragment(n):
        s = r.choices(AA, WEIGHTS, k=n)
        if case == 4 and r.random()<.22:
            motif = r.choices('AGSPQLE', k=r.randint(3,8))
            s[:n//2] = (motif*n)[:n//2]
        s[-1] = r.choice('KR')
        return ''.join(s)

    def change(s, intensity):
        a = list(s)
        for j,x in enumerate(a):
            if r.random() < intensity:
                a[j] = r.choice(AA)
        return ''.join(a)

    families = []
    for i in range(32):
        families.append([[] for _ in range(12)])
    for i in range(modules//2):
        length = r.randint(scale//2, scale*3//2)
        if case in (3,9) and i%13==0:
            length *= 3
        ancestral = fragment(length)
        pool = list(range(32))
        if case==1 and r.random()<.7:
            start = 16*r.randrange(2)
            pool = pool[start:start+16]
        if case==10 and r.random()<.35:
            pool = pool[:20]
        for c in r.sample(pool, r.randint(2,2*sharing-2)):
            variant = change(ancestral,.004 if case!=8 else .013)
            # Alternative domain inclusion in partially overlapping isoforms.
            family = families[c]
            omit = set()
            if r.random() < (.80 if case!=6 else .85):
                # Linked groups of isoforms lose domains together. Other
                # boundaries vary independently within each family.
                groups = list(range(0,len(family),3))
                drop = r.sample(groups, r.randint(1,2))
                omit = {k+j for k in drop for j in range(3)}
                if r.random() < .40:
                    omit.add(r.randrange(len(family)))
            for idx,b in enumerate(family):
                if idx in omit:
                    continue
                p = change(variant,rate*.25)
                if r.random()<trim*.30:
                    j = r.randint(1,len(p)//3)
                    p = p[j:] if r.random()<.5 else p[:-j]
                if case==6 and r.random()<.003:
                    continue
                b.append(p)
                if case==7 and r.random()<.15:
                    b.append(p)
    bins = [b for f in families for b in f]
    for b in bins:
        b.extend(fragment(r.randint(16,37)) for i in range(1 if extra==1 or r.random()<.7 else 2))
        r.shuffle(b)
        if case in (2,11):
            b.append(fragment(r.randint(1,4)))
    r.shuffle(bins)
    queries=[]
    for i in range(1600):
        s = r.choice(r.choice(bins))
        n = r.randint(5,8) if r.random()<short else r.randint(9,29)
        if len(s)<n or r.random()<noise:
            q = fragment(n)
        else:
            end = len(s) if r.random()<.45 else r.randint(n,len(s))
            q = s[end-n:end]
            if i%3==0:
                q=change(q,.075)
            if case==5 and i%4==0:
                q=q.replace('I','L')
            if case==11 and i%3==1:
                j=n//2
                q=q[:j]+q[j+1]+q[j]+q[j+2:]
        if case==9 and i%6==1:
            q = queries[-1][1]
        queries.append((r.choice([75,80,85,90,95,99,100]),q))
    return (f"{len(bins)} {len(queries)} {loss}\n"+
            ''.join('*'.join(b)+'\n' for b in bins)+
            ''.join(f"{d} {q}\n" for d,q in queries)).encode()
