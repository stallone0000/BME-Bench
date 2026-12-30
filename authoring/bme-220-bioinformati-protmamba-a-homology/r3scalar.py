import math, numpy as np, verify_hidden as h
from core.modules import compress,calibrate
from core.fim import pack
for n in (27,28,31,32,33,35,36,43,44,51,52,64,65,129,257,1024):
    rows=['-Ag-C','L','q'*(n-10)]
    spans=[[(0,1)],[],[]]
    ids,pos=pack(rows,spans)
    ri,rp,m=h.ref_pack(rows,spans)
    assert len(ids)==n and np.array_equal(ri,ids) and np.array_equal(rp,pos)
    data=calibrate(ids,pos,123+n)
    blob=compress(ids,pos,123+n)
    ok,_,P,Q=h.decode_and_validate_archive(blob,data[:,:,0])
    assert ok
    rep=h.replay_and_score(P,Q,data,m["chain_ends"],m["moved_preceding"],n>35)
    ref=rep.get("metrics",{})
    u=np.zeros((12,3)); v=u.copy()
    z=[0.]*6
    er={k:[] for k in h.SUITE_CEILINGS}
    peak=0.
    end=set(np.flatnonzero(np.r_[ids[1:]==0,True]))
    hist=[]
    for i in range(n):
        read=[]; cache=0.
        k=i in end or (i+1)%32==0
        for l in range(12):
            offset=(i//32*12+l)*19
            rec=blob[offset:offset+19]
            base=(rec[i%32//2]>>(4*(i%2)))%16
            if base>=8: base-=16
            word=int.from_bytes(rec[16:],'little')
            fine=base+.5*sum((word>>(3+5*r))%32==i%32 for r in range(word%8))
            assert P[i,l]==base and Q[i,l]==fine
            d=data[i,l]
            for j in range(3):
                u[l,j]=u[l,j]*d[j+1]+d[j+4]*(base-d[0])
                v[l,j]=v[l,j]*d[j+1]+d[j+4]*(fine-d[0])
                if k: er['switch'].append((v[l,j]-u[l,j])**2)
            read.append(sum(v[l,j]*d[7+j] for j in range(3)))
            if i>=27 and (i-27)%8==0:
                which=((i-27)//8)%2
                cached=hist[-16][which]
                cache+=sum(d[j+7]*cached[l,j] for j in range(3))
        if i>=27 and (i-27)%8==0:
            er[['preview','full'][which]].append((cache/math.sqrt(12.))**2)
        hist.append((u.copy(),v.copy()))
        for j in range(6):
            z[j]=z[j]*.985+sum(read[2*j:2*j+2])/math.sqrt(2)
            er['shared'].append(z[j]**2)
            if i==5:
                for l in (2*j,2*j+1): er['moved'].append((read[l]+.65*z[j])**2)
        states=[*u.flat,*v.flat,*z]
        peak=max(peak,max(map(abs,states)))
        weight=4 if i in end else int(min(e for e in end if e>=i)-i<=3)
        er['handoff'] += [sum(x*x for x in states)/78]*weight
    for label,values in er.items():
        if ref:
            np.testing.assert_allclose(ref[label],np.mean(values),rtol=2.e-8,atol=1.e-22)
    assert abs(rep['max_abs']-peak)<1.e-12 and peak<=h.MAX_EXCURSION
    print(n,'pass')
