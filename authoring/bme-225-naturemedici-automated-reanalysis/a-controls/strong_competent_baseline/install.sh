#!/bin/bash
set -eu
bash /solution/solve.sh
cat >>/workspace/utils.py <<'PY'

_joint = estimate
def estimate(case,pairs):
    # Demultiplex using the full QC trajectory before family inference.
    # Retain uncertainty at each position as a soft assignment.
    if 'rack' not in case['sites'][0]:
        return _joint(case,pairs)
    def transition(x,rho):
        return [(1-rho)*v+rho*sum(x)/6 for v in x]
    def update(x,y):
        z=[a*b for a,b in zip(x,y)]
        return [v/sum(z) for v in z]
    forward=[]
    msg=[1/6]*6
    for site in case['sites']:
        rho,weights,_=site['rack']
        msg=update(transition(msg,rho),weights)
        forward.append(msg)
    msg=[1/6]*6
    sites=[]
    for site,prior in zip(case['sites'][::-1],forward[::-1]):
        rho,weights,counts=site['rack']
        sites.append(dict(site,rack=[1,update(prior,msg),counts]))
        msg=transition(update(msg,weights),rho)
    return _joint(dict(case,sites=sites[::-1]),pairs)
PY
