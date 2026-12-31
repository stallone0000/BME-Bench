"""Cross-check the scoring implementation by plain path enumeration."""
import itertools, numpy as np
from run_verifier import *
from model.norm_ms_quantizer import NormMSVectorQuantizer
from model.standard_1020_chorder import ms_ch_dict,standard_1020
from ref_model import LEVELS, STANDARD_1020
assert list(ms_ch_dict.values())==LEVELS and standard_1020==STANDARD_1020
decoder = RefDecoder()
cap = NormMSVectorQuantizer()
for i,regime in enumerate(REGIMES):
    frames,truth,_ = generate_scored_recording(9290000+i,regime)
    rng = np.random.default_rng(90002+i)
    pred = []
    W,L,A,I,F = ([] for _ in range(5))
    for fr,tr in zip(frames,truth):
        p = rng.dirichlet(np.ones(5),size=142)
        wire = lambda x: cap.decode(x[None],fr['book'],fr['kernels'])[0]
        d = wire(p)
        a = np.linalg.norm(d.reshape(-1,3,2),axis=-1)
        assert check_physical_output(p,a,fr['book'],fr['kernels'],decoder)[0]
        pred.append((p,a))
        c = wire(np.eye(5)[tr['nodes']])
        np.testing.assert_allclose(c,tr['C'],atol=1e-11)
        present = set(fr['names'])
        for v,grp in enumerate(sum(LEVELS,[])):
            if v < 4 or not present.intersection(grp): continue
            z = tr['nodes'][v]
            usual = np.argmax(fr['local_p'][v-4,tr['nodes'][PARENTS[v]]])
            (F if z==usual else I).append(np.linalg.norm(np.eye(5)[z]-p[v])**2)
        atoms = compute_contribs(fr['book'],fr['kernels'])
        means = cap.regional(d[None]-c[None])[0]
        for j,name in enumerate(standard_1020):
            _,zone,v2,v3,v4 = ELEC_ANC[j]
            if tr['changed'][j] and name in present:
                L.append(np.mean(((d[j]-c[j]-means[v2-4])@fr['bank'])**2))
            if present.intersection(LEVELS[1][zone-1]):
                cs,w = c[j:j+1], np.ones(1)
            else:
                roots = range(5) if not present else [tr['nodes'][0]]
                nodes = np.array(list(itertools.product(roots,*([range(5)]*4))))
                cs = atoms[np.arange(5),nodes].sum(1)
                w = fr['zone_p'][zone-1,nodes[:,0],tr['prev_zones'][zone-1],nodes[:,1]]
                if not present: w *= fr['global_p'][tr['prev_root'],nodes[:,0]]
                for k,v in enumerate((v2,v3,v4),2):
                    w *= fr['local_p'][v-4,nodes[:,k-1],nodes[:,k]]
                np.testing.assert_allclose(w.sum(),1.)
            W.append(w @ np.sum((cs-d[j])**2,1)/2)
            A.append(w @ np.sum((np.linalg.norm(cs.reshape(-1,3,2),axis=2)-a[j])**2,1)/2)
    expected=[np.sqrt(np.mean(W)),np.mean(L),np.sqrt(np.mean(A))]+[np.mean(z) for z in (I,F)]
    actual=score_recording(frames,truth,pred,decoder)
    np.testing.assert_allclose(list(actual.values()),expected,rtol=1e-11)
    print(regime,'OK',np.max(abs(np.array(expected)-list(actual.values()))))
