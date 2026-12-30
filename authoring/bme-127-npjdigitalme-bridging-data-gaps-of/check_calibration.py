"""Confirm that the more stringent objectives preserve the independent trial."""
from verify_round import *
old=a/'calibration/r1/pre-cap'
previous=json.loads((old/'r1/freeze.json').read_text())
assert cfg['seed_offset']==previous['seed_offset']
assert cfg['bank']==previous['bank']
assert (old/'sampler.py').read_text().replace('.094**2','.092**2')==(t/'solution/sampler.py').read_text()
def numbers(r):
    return [r['pooled'][n] for n in names]+[max(c['errors'][n] for c in r['cases']) for n in names]
def results(file):
    r=json.loads(file.read_text())
    assert r['reward']==1. and r['counts']['pass']==12
    return numbers(r)
def before(seed):
    return results(a/f'calibration/r1/first-cap/recheck-{seed}/results.json')
limits=previous['limits']['pool']+previous['limits']['single']
assert P+S==[min(x, math.floor(1e4*min(y,z)/.721)/1e4)
             for x,y,z in zip(limits,before(988751687),before(325342885))]
for k in ('oracle','oracle_val'):
    prev=json.loads((old/('r1/'+k+'.json')).read_text())
    prev.pop('peak_bytes')
    assert prev==body(k)
    print(k,'unchanged including all 48 response errors')
out={}
for seed in (988751687,325342885):
    stats=results(a/f'calibration/r1/recheck-{seed}/results.json')
    margins=[100*(1-x/y) for x,y in zip(stats,P+S)]
    assert max(margins)<28
    print(seed,[round(x,4) for x in margins])
    out[seed]=dict(scores=stats,headroom=margins)
(root/'calibration.json').write_text(json.dumps(out,indent=2)+'\n')
