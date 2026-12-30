"""Check that profile indexing commutes with transfer and is never realigned."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
import hidden_suite as h, verify as v, trusted_bridge as bridge
import cluster, consensus
for cfg in h.EXPERIMENTS[::3]:
    e=h.generate_experiment(cfg)
    q={key:e[key] for key in ('freq','het','ambient','rho','rate','k')}
    q.update(alt=e['disc_alt'],ref=e['disc_ref'])
    label,stats=bridge.project(q,cluster.initialize(**q))
    mapping=v.score_discovery(label,e)[0]
    stats=v.initial_stats(stats)
    k=cfg['k']
    perm=np.arange(k)
    perm[[0,1]]=perm[[1,0]]
    cols=np.r_[perm,[v.pair_col_index(perm[i],perm[j],k) for i,j in zip(*np.triu_indices(k,1))]]
    for lane in range(4):
        data=h.next_panel(e,lane)
        data.update(stats)
        g,p=bridge.validate(data,consensus.resolve(**data))
        if lane:
            # The alternate stream differs only in the first committed column order.
            alternate=dict(data,**other)
            g1,p1=bridge.validate(alternate,consensus.resolve(**alternate))
            print("max_abs_diff",abs(g1-g[perm]).max(),abs(p1-p[:,cols]).max())
            assert np.array_equal(p1.argmax(1),cols[p.argmax(1)])
            correct=v.score_readout(g,p,mapping,e)
            swapped=v.score_readout(g1,p1,mapping,e)
            assert swapped['singlet_rms']>correct['singlet_rms']
            print(cfg['family'],lane+1,correct['singlet_rms'],swapped['singlet_rms'],flush=True)
        else:
            p1=p[:,cols]
        stats=bridge.transfer(data,p)
        other=bridge.transfer(data,p1)
        for key,x in stats.items():
            print("max_transfer_diff",key,abs(other[key]-x[perm]).max())
            assert np.array_equal(abs(other[key][:,None]-x).sum(2).argmin(1),perm)
print('PASS: a profile transposition on the first commit persists through all later lanes')
