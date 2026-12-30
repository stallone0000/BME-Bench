"""Isolate the two independent cross-lane effects and complementary mass constraints."""
import sys, numpy as np
sys.path[:0]=['/workspace','/tests']
import bridge, hidden_suite as h
rng=np.random.default_rng(2234168)
# Opposite homozygotes identify both share vectors exactly regardless of ASE.
geno=np.array([[0]*160,[2]*160],dtype='u1')
orient=np.arange(40)%2
pairs=np.tile([0,1],(40,1))
a,b=h.split_expression(rng,geno,np.full(160,.18),np.arange(20)%2,pairs,orient,.23)
assert np.array_equal(a[:20],b[:20])
assert np.allclose(a[20:]+b[20:],1)
assert np.allclose(a[20:,0],np.where(orient==0,.77,.23))
x,identity=h.load_libraries(rng,a,b)
assert np.array_equal(x.reshape(-1,10,160)[:,:5].reshape(-1,160),a[identity.reshape(-1,10)[:,:5].ravel()])
assert np.array_equal(x.reshape(-1,10,160)[:,5:].reshape(-1,160),b[identity.reshape(-1,10)[:,5:].ravel()])
for spec in h.build_experiment_specs()[::6]:
    session=h.ExperimentSession(spec)
    session.build_discovery()
    q,*_=session.generate_lane(1,None)
    k,w=spec.k,spec.l//2
    events=np.eye(k*(k+1)//2)[np.arange(spec.m)%k]
    g=np.zeros((k,2*w))
    g[0,w:]=np.linspace(.001,1,w)
    z,keep=bridge.retain(q,g,events)
    z2,keep2=bridge.retain(q,g[:,::-1].copy(),events)
    # Reversing the whole array places all zeros in the outgoing panel, forcing stable ties.
    assert np.array_equal(keep2,np.arange(2*w//3))
    assert not np.array_equal(np.sort(keep),np.sort(keep2))
    permuted=events.copy()
    permuted[:,:k]=np.roll(events[:,:k],1,axis=1)
    z3,keep3=bridge.retain(q,g,permuted)
    assert np.array_equal(keep,keep3)
    for key in z:
        assert np.allclose(np.roll(z[key],1,axis=0),z3[key])
        assert not np.allclose(z[key],z3[key])
    other=h.ExperimentSession(spec)
    other.build_discovery()
    ref,*_=other.generate_lane(1,None)
    assert np.array_equal(ref['alt'],q['alt'])
    l1,*_=session.generate_lane(2,keep)
    l2,*_=other.generate_lane(2,keep2)
    d1=l1['alt']+l1['ref']
    d2=l2['alt']+l2['ref']
    assert np.array_equal(d1[:,w:],d2[:,w:])
    assert not np.array_equal(d1[:,:w],d2[:,:w])
    assert np.array_equal(np.flatnonzero(d1[:,:w].sum(0)),np.sort(keep))
    assert np.array_equal(np.flatnonzero(d2[:,:w].sum(0)),keep2)
    try:
        session.generate_lane(4,keep)
    except AssertionError:
        pass
    else:
        raise AssertionError("accepted lookahead")
    print(spec.regime, 'changed active loci',len(set(keep)^set(keep2)),'changed count entries',int((z['count']!=z3['count']).sum()))
print('PASS: share inversion, barcode association, no skipped captures, separate dosage and event interventions')
