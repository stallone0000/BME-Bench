"""Standalone timing-independent diagnostic, no reward calculation."""
import sys,json,tempfile
from pathlib import Path
sys.path[:0]=['/tests','/workspace']
import verifier_core as v
import numpy as np
import torch, training
cfg=next(c for c in v.SITES if c.name=='compound')
scores=[]
with tempfile.TemporaryDirectory() as wd:
    for i in range(v.COHORTS):
        c=v.generate_cohort(cfg,i)
        z,error,duration=v.run_extract_subprocess(c['batch'],Path(wd),str(i))
        assert error is None,error
        assert z.shape==(424,6,5) and np.isfinite(z).all()
        assert np.allclose(z[400:],z[:400:17][::-1],rtol=1e-5,atol=1e-6)
        x=torch.from_numpy(z[:400])
        labeled=x[c['idx_lab']],torch.from_numpy(np.log(c['y_lab']))
        weak=[x[w] for w in c['idx_w']]
        p=training.train(labeled,(weak[0],weak,x[c['idx_s']]),x[c['idx_test'].ravel()])
        assert np.all((0<p)&(p<=200))
        scores.append(v.compute_cohort_metrics(p.reshape(80,2,6),c['y_test']))
        print('cohort',i,'extract',duration,flush=True)
site={k:float(np.mean([row[k] for row in scores])) for k in v.METRIC_KEYS}
print(site)
Path('/logs/verifier/diagnostic.json').write_text(json.dumps(dict(suite=v.SUITE,cohorts=scores,compound=site,limits=v.SITE_CEILING[cfg.name]),indent=2)+'\n')
