from itertools import combinations
def history(c):
    # Independent eligibility replay, including review-star maxima per endpoint.
    out = []
    recorded = set()
    for t, release in enumerate(c['rounds']):
        if not release['green']:
            continue
        usable = {}
        for i, (s,(label,star)) in enumerate(zip(c['sites'],release['ratings'])):
            if 'benign' in label.lower() and star:
                continue
            path = 'pathogenic' in label.lower()
            if not path and ((s['af'] or 0)>=.01 or (s['AC']>4 and s['AF']>=.03)):
                continue
            tags = set(range(1,star+1)) if path else set()
            for a in s['csq']:
                if a['gene_id']!=c['gene'] or (a['biotype'] not in ('protein_coding','snRNA') and 'NM' not in a.get('mane_id','')):
                    continue
                if a.get('am_pathogenicity',0)>=.85:
                    tags.add('weak')
                if set(a['consequence'].split('&')) & {'stop_gained','frameshift','splice_acceptor','splice_donor'}:
                    tags.add('lof')
            if tags:
                usable[i]=tags
        for i,j in combinations(usable,2):
            a,b = c['sites'][i],c['sites'][j]
            if a['confirmed'] and a['confirmed']==b['confirmed'] or a['phase'] and a['phase']==b['phase']:
                continue
            if usable[i]|usable[j]=={'weak'}:
                continue
            facts = {(i,j,k,v) for k in (i,j) for v in usable[k]}
            if facts-recorded:
                out.append([t,i,j])
                recorded.update(facts)
    return out

import sys,json
from utils import estimate
from run_small_filtering import dispatch,annotate

def run(c):
    events=history(c)
    pairs=sorted({(i,j) for _,i,j in events})
    origin,scores,*extra=estimate(c,pairs)
    masks=[annotate(c,r) for r in c['rounds']]
    return [events,origin,scores,dispatch(c,masks,events,pairs,scores,*extra),*extra]

if __name__=='__main__':
    for line in sys.stdin:
        print(json.dumps([run(c) for c in json.loads(line)]))
