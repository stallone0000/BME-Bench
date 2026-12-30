#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^def interaction/,$d' inverse.py
# Integrate over an independent standard normal foil in each run.
sed -i '/^    a, b = PAIR.T/,/^    cov = post/c\    a = np.arange(slots)\n    ix = np.arange(count).reshape(slots,d)\n    mu = (obs @ proj)[:,ix] - (cue @ proj)[a[:,None],ix]\n    cov = post[ix[:,:,None],ix[:,None,:]]' inverse.py
sed -i 's/np.eye(2\*d)/np.eye(d)/' inverse.py
sed -n '/^def _log_prob/,$p' /controls/r0_winner/inverse.py | sed 's/_run_terms(p, run)/terms(p, run)[:3]/; s/from scipy.special import logsumexp//' >> inverse.py
sed -i "s/return precision-eye, h, norm, evidence.*$/return precision-eye, h.transpose(1,0,2), norm.T/" inverse.py
echo 'from scipy.special import logsumexp' >> inverse.py
