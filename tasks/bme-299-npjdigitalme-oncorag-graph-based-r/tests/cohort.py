"""Offline virtual molecular pathology archive. No identifiers from real charts."""
import numpy as np

# depth, private probability, complete locus dropout, cellularity, FFPE floor,
# field retention accuracy, field omission, date noise, unavailable report fraction
REGIMES = {
    'core_biopsy':     ( 6, .17, .18, .43, .010, .56, .32, 30, .19),
    'low_fraction':    (10, .21, .17, .22, .009, .57, .33, 28, .24),
    'archival':        ( 8, .21, .22, .46, .035, .59, .40, 27, .28),
    'near_clones':     ( 9, .09, .14, .49, .008, .54, .35, 23, .23),
    'panel_dropout':   (10, .18, .47, .47, .010, .52, .32, 25, .25),
    'pooled_dates':    ( 8, .19, .15, .46, .012, .51, .26, 75, .22),
    'header_loss':     ( 8, .22, .14, .43, .012, .42, .62, 21, .23),
    'label_collision': ( 7, .21, .14, .51, .014, .32, .28, 19, .19),
    'small_aliquots':  ( 4, .22, .22, .54, .009, .53, .27, 26, .29),
    'mixed_purity':    ( 7, .20, .19, .42, .012, .48, .32, 22, .21),
    'incomplete':      ( 7, .18, .21, .47, .011, .46, .34, 21, .39),
    'referral_delay':  ( 9, .18, .15, .41, .008, .40, .32, 34, .25),
}
GENES = 'BRCA1 BRCA2 TP53 PALB2 ATM CHEK2 PTEN PIK3CA ESR1 ERBB2 AKT1 RB1 CDH1 NF1 RAD51C RAD51D'.split()
TEXT = {
    'POS': ['Pathogenic variant identified in {}.', '{}: pathogene Variante nachgewiesen.'],
    'NEG': ['No pathogenic alteration detected in {}.', '{} ohne Mutationsnachweis.'],
    'VUS': ['{} variant of uncertain significance.', '{}: Variante unklarer Signifikanz.'],
    'NA': ['{}: insufficient material for analysis.', '{}: Material nicht ausreichend.']
}

def generate(r, regime):
    d, private, drop, cell, noise, acc, miss, jitter, absent = REGIMES[regime]
    k, b, l = 5, 8, 14
    # A bank of blocks from related regions. Permutations map report row -> block.
    order = np.array([np.arange(k)] + [r.permutation(k) for _ in range(b)])
    shape = (b+1,k)
    panels = np.array(GENES).reshape(b,2).tolist()
    # Linked low-pass identity panel, separate from all diagnostic gene calls.
    trunk = r.random(l) < .17
    variant = trunk | (r.random((k,l)) < private)
    clonal = r.uniform(.60, 1., (k,l)) * variant
    cellularity = np.clip(cell + r.normal(0, .16 if regime=='mixed_purity' else .07, shape), .10, .85)
    depth = r.poisson(d*r.lognormal(0,.3,(b+1,1,l)), (*shape,l))
    depth[r.random(depth.shape)<drop] = 0
    errors = noise * r.lognormal(-.20,.65,(b+1,1,l))
    freq = np.clip(.5*cellularity[:,:,None]*clonal[order] + errors, .001, .69)
    alt = r.binomial(depth,freq)
    purity = np.round(np.clip(cellularity+r.normal(0,.045,shape),.05,.95),2)
    # Register dates are exact. Batch delays are correlated inside a referral.
    dates = r.integers(0,101,k)
    day = dates[order] + np.rint(r.normal(0,jitter,shape)).astype(int)
    if regime == 'referral_delay':
        day += r.integers(0,61,(b+1,1))
    day[0] = dates
    has_date = r.random(shape) > .22
    has_date[0] = True
    # Three incomplete categorical entities: block, accession and slide aliases.
    fields = np.broadcast_to(order[:,:,None], (*shape,3)).copy()
    corrupt = r.random(fields.shape) > (acc-.12)
    fields[corrupt] = r.integers(0,k,corrupt.sum())
    fields[0] = np.arange(k)[:,None]
    keep = r.random(fields.shape) >= miss
    keep[0] = True
    cipher = [r.permutation(k) for _ in range(3)]

    notes, calls, ids = [], np.full((b,k,2), 'NA', dtype='<U3'), np.full((b,k,2),-1)
    lang = int(r.integers(2))
    # Ascertainment enriched for altered and indeterminate panels. Results within
    # a patient share a background call, with lesion and technical discordance.
    common = r.choice(['POS','NEG','VUS'],(b,2),p=[.21,.64,.15])
    for t,i in np.ndindex(shape):
        tags = [f'field{f}-{cipher[f][fields[t,i,f]]}' for f in range(3) if keep[t,i,f]]
        sentences = []
        if t:
            s = order[t,i]
            for col,gene in enumerate(panels[t-1]):
                call = str(common[t-1,col])
                if r.random()<.34:
                    call = str(r.choice(['POS','NEG','VUS'],p=[.21,.64,.15]))
                if r.random()<absent:
                    call = 'NA'
                calls[t-1,s,col] = call
                sentences.append(dict(text=TEXT[call][lang].format(gene),gene=gene,
                                      call=call, family=False, planned=False))
            gene = panels[t-1][int(r.integers(2))]
            plan = bool(r.integers(2))
            text = ('If {} positive, request review.' if plan else 'Mother with pathogenic {} variant.')
            sentences.append(dict(text=text.format(gene), gene=gene, call='POS',
                                  family=not plan, planned=plan))
            r.shuffle(sentences)
            for j,m in enumerate(sentences):
                m['id'] = ((t-1)*k+i)*3+j
                if not (m['planned'] or m['family'] or m['call']=='NA'):
                    ids[t-1,s,panels[t-1].index(m['gene'])] = m['id']
        notes.append(dict(sentences=sentences, day=int(day[t,i]) if has_date[t,i] else None,
                          tags=tags, depth=depth[t,i].tolist(), alt=alt[t,i].tolist(),
                          purity=float(purity[t,i])))
    return dict(notes=notes,panels=panels), (order[1:],calls,ids)
