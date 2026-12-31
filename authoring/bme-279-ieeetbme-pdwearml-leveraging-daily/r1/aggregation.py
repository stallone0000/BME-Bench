from pathlib import Path
from metrics import rows
from headroom import audit
import json
heldout=['release_validation','release_v2','release_v3']
def counts(run):
    c=json.loads((Path(run)/'results.json').read_text())['cases']
    rs=[i['metrics'] for i in c if i['name'].startswith('R')]
    counts=[]
    for r in rs:
        q,a,c=r['n_quiet'],r['n_active'],r['n_transition']
        assert q+a+c==256*81
        counts.append([q+a+c,q,a,c,q+a+c])
    return [[sum(x) for x in zip(*counts)]]+counts

def combined():
    numbers=[rows(r) for r in heldout]
    weights=[counts(r) for r in heldout]
    scores=[]
    for i in range(5):
        scores.append([sum(n[i][j]*w[i][j] for n,w in zip(numbers,weights))/
                       sum(w[i][j] for w in weights) for j in range(5)])
    ref=rows('release_dev')
    h=audit('release_dev')
    margins=[[100-(100-h[i][j])*scores[i][j]/ref[i][j] for j in range(5)] for i in range(5)]
    return scores,margins
