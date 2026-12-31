"""Synthetic literature panels. All statements are simulated, including nulls."""
import numpy as np
import pandas as pd

FOOD = ('high fat diet|sugar sweetened beverage|sodium|whole grain|added sugar|'
        'fermented milk|olive oil|dietary fibre|dietary cholesterol|plant protein|'
        'red meat|low carbohydrate diet|saturated fat|fish oil|Western diet|fruit|'
        'coffee|legumes|omega-3 fatty acids|butter|Mediterranean diet|wheat flour|'
        'oat bran|sucrose|unsaturated fat|margarine|nuts|glucose syrup|yoghurt|'
        'vegetable oil|seafood|refined carbohydrate').split('|')
OUT = ('obesity|type 2 diabetes|insulin resistance|liver injury|hypertension|'
       'insulin sensitivity|metabolic syndrome|overweight|fatty liver|cardiovascular disease|'
       'LDL cholesterol|HDL cholesterol|alanine aminotransferase|C-reactive protein|insulin|'
       'triglycerides|fasting glucose|uric acid|butyrate|lactate|'
       'Firmicutes|Bacteroidetes|Bifidobacterium|Akkermansia').split('|')
KINDS = ['foodRelated']*len(FOOD)+['diseasePhenotype']*10+['proteinEnzyme']*5+['metabolite']*5+['microbiome']*4
NAMES = np.array(FOOD+OUT)
# Competing readings of the same biomedical claim, including the positive
# correlation vs increased level ambiguity and the two negative classes.
ALT = np.array([[6,1,2,3,8,9],[3,3,0,2,6,8],[4,4,0,1,6,8],[1,1,0,4,4,9],
                [2,2,0,3,3,9],[7,7,0,8,9,1],[0,0,1,2,8,9],[5,5,0,8,9,2],
                [9,9,0,1,2,6],[8,8,0,0,3,4]])
# case mix, probabilities of a legacy sign/null mapping per adapter,
# abstention, background passages, study heterogeneity, shared extraction.
PANELS = [
 ('lipids', .32,.12,.09,.16,.27,.22),
 ('microbiota', .20,.33,.11,.26,.26,.15),
 ('null_results', .15,.39,.05,.20,.33,.32),
 ('substitutions', .25,.21,.12,.18,.30,.32),
 ('risk_factors', .32,.20,.08,.17,.38,.18),
 ('heterogeneous', .22,.30,.06,.24,.53,.20),
 ('inverse_contrasts', .43,.15,.10,.19,.28,.19),
 ('inflammation', .26,.27,.16,.19,.29,.13),
 ('comparators', .39,.26,.06,.16,.33,.35),
 ('background', .18,.29,.08,.36,.30,.16),
 ('metabolic', .24,.24,.12,.20,.37,.28),
 ('sparse_evidence', .29,.32,.13,.23,.27,.23)]
MIX = np.array([
 [13,19,20,10,10,0,6,0,14,8],[12,9,8,22,21,0,5,0,9,14],
 [9,11,10,8,7,0,5,0,34,16],[12,12,11,9,9,0,9,0,17,21],
 [23,15,12,6,6,0,15,0,12,11],[14,14,14,12,11,0,9,0,14,12],
 [9,12,28,8,17,0,6,0,11,9],[18,13,15,10,13,0,9,0,12,10],
 [12,23,21,7,8,0,9,0,11,9],[16,11,12,10,9,0,7,0,12,23],
 [13,14,12,17,15,0,8,0,12,9],[12,10,11,9,10,0,7,0,21,20]])
def make(seed, k):
    rng = np.random.default_rng([seed, k])
    _, sign, null, miss, bg, hetero, shared = PANELS[k]
    batches, size, edges = 40, 120, 320
    n = size*batches
    # Enrich the panel for the phenotype under review.
    w = np.ones(len(OUT))
    w[[[10,11,15],[20,21,22,23],[0,4,5],[],[1,4,9],[],[2,5],[3,12,13],
       [0,7],[],[1,2,6,16],[8,17,18]][k]] = 3
    pairs = np.array([(i,j) for i in range(len(FOOD)) for j in range(len(FOOD),len(NAMES))])
    nf = 85 if k==3 else 28
    pairs = pairs[rng.choice(len(pairs),edges-nf,replace=False,p=np.tile(w/w.sum(),len(FOOD))/len(FOOD))]
    # Replacement or ingredient links between dietary exposures
    ff = [(i,j) for i in range(len(FOOD)) for j in range(i+1,len(FOOD))
          if i in (0,3,5,11,14,20,24,28) or j in (11,14,20,28)]
    pairs = np.vstack([pairs,np.array(ff)[rng.choice(len(ff),nf,replace=False)]])
    def draw(e):
        a = rng.choice(10,len(e),p=MIX[k]/MIX[k].sum())
        food = e >= edges-nf
        a[food] = rng.choice([0,5,7,8,9],food.sum(),p=[.1,.36,.32,.12,.1])
        return a
    freq = rng.uniform(.4,1.6,edges)
    e = rng.permutation(np.r_[np.tile(np.arange(edges),6),
                              rng.choice(edges,n-6*edges,p=freq/freq.sum())])
    dominant = draw(np.arange(edges))
    doc = np.where(rng.random(n)<hetero,draw(e),dominant[e])
    length = rng.integers(2,6 if k==11 else 7,n)
    d = np.repeat(np.arange(n),length)
    m = len(d)
    b = d//size
    sec = rng.choice(3,m,p=[.66-bg/2,.34-bg/2,bg])
    y = np.where(rng.random(m)<np.choose(sec,[.09,.20,.62]), draw(e[d]),doc[d])
    y[(sec==2)&(rng.random(m)<.40)] = 9
    # Batch is a source archive / extraction version. Base accuracy differs
    # by source, archive, semantic family, and local negation complexity.
    difficulty = rng.normal(0,.095,m)
    z = np.empty((m,5),int)
    for j in range(5):
        hit = rng.uniform(.43,.85,(batches,1))+rng.normal(0,.095,(batches,10))
        acc = np.clip(hit[b,y]-difficulty-.05*(sec==2),.28,.94)
        alt = ALT[y,rng.integers(6,size=m)]
        t = np.where(rng.random(m)<acc,y,alt)
        if j in (1,3):
            t = np.where(rng.random(m)<shared,z[:,j-1],t)
        z[:,j] = t
    noisy = z.copy()
    for prob,lookup in [(sign,[0,2,1,4,3,5,6,7,8,9]),(null,[0,1,2,3,4,5,6,7,9,8])]:
        change = rng.random((batches,5))<prob
        noisy = np.where(change[b],np.array(lookup)[noisy],noisy)
    noisy[rng.random(noisy.shape)<miss] = -1
    audit = np.full(m,-1)
    for h in range(batches):
        ix = rng.choice(np.flatnonzero(b==h),12,replace=False)
        audit[ix] = y[ix]
    # Randomized IDs and row order remove latent topic and class ordering.
    idx = rng.permutation(m)
    # One article may cover several outcomes of the same exposure.
    # Never duplicate an edge in an article.
    groups = {}
    ids = np.empty(n,int)
    names = rng.permutation(n)
    count = 0
    for i,edge in enumerate(e):
        bucket = groups.setdefault((i//size, pairs[edge,0]),[])
        if not bucket or edge in bucket[-1][1] or len(bucket[-1][1])>=4 or rng.random()<.24:
            bucket.append((names[count],set()))
            count += 1
        ids[i] = bucket[-1][0]
        bucket[-1][1].add(edge)
    df = pd.DataFrame(dict(PMCID=ids[d], batch=b, section=sec, audit=audit))
    for j in range(5):
        df['r'+str(j)] = noisy[:,j]
    mentions = pairs[e[d]].copy()
    rev = rng.random(m)<.5
    mentions[rev] = mentions[rev,::-1]
    code = rng.permutation(len(NAMES))
    for j in range(2):
        v = mentions[:,j]
        p = f'e{j+1}_'
        df[p+'type'] = np.array(KINDS)[v]
        df[p+'text'] = NAMES[v]
        df[p+'annotation_id'] = [f'C{x},A{x}' if t==0 else (f'C{x}' if t%2 else f'A{x}')
                                for x,t in zip(code[v].tolist(),rng.integers(8,size=m).tolist())]
    return df.iloc[idx].reset_index(drop=True),y[idx]
