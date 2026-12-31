"""One small artificial interface fixture."""
import sys
import numpy as np
import pipeline


def fixture():
    rng = np.random.default_rng(8)
    F, L, E, M = 4, 19, 1, 8
    z = np.tile(np.linspace(-5,5,L),F)
    xyz = np.column_stack((np.repeat(np.arange(F)*.1,L),z*0,z))
    pattern = rng.normal(size=(E,M,20))
    pattern -= pattern.mean(-1,keepdims=True)
    pattern /= np.maximum(pattern,0).sum(-1,keepdims=True)
    return dict(monitor=np.zeros((E,M//2)), pool=np.zeros(F,dtype=np.int64), xyz=xyz, lengths=np.full(F,L), branch=np.arange(F)%2,
                ve=rng.uniform(1,80,(F*L,80)), diameter=np.arange(F)+5.,
                width=rng.uniform(100,300,(E,M)), pattern=pattern,
                measured=rng.uniform(.5,1,(E,F,M)))


if __name__ == '__main__':
    study = fixture()
    if '--run' in sys.argv:
        out = pipeline.run(study)
        for k,s in dict(mix=(1,4),gain=(1,20),rho=(4,),tau=(4,)).items():
            assert out[k].shape == s and out[k].dtype == np.float64
    else:
        assert callable(pipeline.steering.calibrate)
        assert callable(pipeline.selectivity.excitability)
    print('Interface OK')
