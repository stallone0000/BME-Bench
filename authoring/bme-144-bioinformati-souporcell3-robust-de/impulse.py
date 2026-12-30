"""One-lane intervention with the original consensus module. No changes to scored runs."""
import sys
sys.path[:0]=['/tests','/workspace']
import hidden_suite as suite
import verify, trusted_bridge as bridge
import cluster, consensus, numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location('original', '/old/consensus.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
for cfg in suite.EXPERIMENTS[::3]:
    exp = suite.generate_experiment(cfg)
    data = {key:exp[key] for key in ['freq','het','rho','ambient','rate','k']}
    data.update(alt=exp['disc_alt'],ref=exp['disc_ref'])
    labels, stats = bridge.project(data,cluster.initialize(**data))
    mapping,_,_,_=verify.score_discovery(labels,exp)
    stats = verify.initial_stats(stats)
    for step in range(4):
        batch=suite.next_panel(exp,step)
        batch.update(stats)
        g,p = bridge.validate(batch,(old if step == 0 else consensus).resolve(**batch))
        print(cfg['family'],step+1,verify.score_readout(g,p,mapping,exp),flush=True)
        stats=bridge.transfer(batch,p)
