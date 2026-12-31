from pathlib import Path
import numpy as np
import grader, generator, ref_metrics, pipeline
from geometry_check import *
from unittest.mock import Mock

def loss(r, y, case):
    # Sort tails independently and obtain all prefixes via public upstream code.
    def upper(e):
        return np.sort(e.ravel())[::-1][:(e.size+19)//20].mean()
    p,g,v,_ = pipeline.features(r,case)
    q,h,w,_ = pipeline.features(y,case)
    err = abs(p-q)
    miss = np.clip(np.maximum(-q,0)-np.maximum(-p,0),0,None)
    trend = []
    for i in range(3,len(y)+1):
        cc = dict(case,fx=case['fx'][:i])
        trend.append(abs(pipeline.features(r[:i],cc)[-1]-pipeline.features(y[:i],cc)[-1]))
    e=r-y
    return dict(skin=.5*(abs(e).mean()+upper(abs(e))),target=.5*err.mean()+.35*upper(err)+.15*upper(miss),
                detail=abs(np.diff(e,axis=2,append=e[:,:,:1])).mean(),
                mask=abs(g-h).mean(),area=abs(v-w).mean(),trend=np.mean(trend))

for i,s in enumerate(generator.REGIME_SPECS):
    case,y = generator.generate_course(s,generator.HORIZONS[i%3],92734+i)
    r = y+rng.normal(0,.4,y.shape)
    got=ref_metrics.score_course(r,y,case)
    for k,v in loss(r,y,case).items():
        np.testing.assert_allclose(got[k],v,atol=1.e-12,rtol=0.)
    for k in grader.POOLED_LIMITS:
        assert abs(ref_metrics.score_course(y,y,case)[k])<1e-12
    def check_packet(c):
        j=len(c['history'])
        assert set(c)==set(case)|{'history'}
        assert np.array_equal(c['history'],r[:j])
        for key,value in case.items():
            expected=value[j:j+1] if key in ('fx','hu','sigma','bone') else value
            assert np.array_equal(c[key],expected,equal_nan=True)
        return r[j:j+1]
    runner=Mock()
    runner.call=check_packet
    assert np.array_equal(grader.IsolatedRunner.stream_course(runner,case),r)
print('Verified current-only packets and prior commits, all prefix slopes, six losses against public features, exact prediction zeros.')
