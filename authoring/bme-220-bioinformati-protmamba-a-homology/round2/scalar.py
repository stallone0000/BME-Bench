"""Check vector scoring against token-by-token byte and state replay."""
import math, numpy as np, verify_b as h
from core.modules import compress,calibrate
from core.fim import pack
for n in (27,28,31,32,33,35,36,43,44,51,52,59,60,64,65,67,68,129,257,1024):
    rows=['-Ag-C','L','q'*(n-10)]
    spans=[[(0,1)],[],[]]
    ids,pos=pack(rows,spans)
    ri,rp,m=h.ref_pack_and_meta(rows,spans)
    assert len(ids)==n and np.array_equal(ri,ids) and np.array_equal(rp,pos)
    data=calibrate(ids,pos,123+n)
    blob=compress(ids,pos,123+n)
    P,Q,err=h.decode_and_validate_archive(blob,data)
    assert not err
    rep=h.replay_and_score(P,Q,data,m,n>35)
    ref=rep.get("metrics",{})
    u=np.zeros((12,3)); v=u.copy(); w=u.copy()
    z=[0.]*6
    er={k:[] for k in h.SUITE_CEILINGS}
    peak=0.
    end=set(np.flatnonzero(np.r_[ids[1:]==0,True]))
    hist=[]
    issued=[[] for _ in z]
    mode=False
    burst=0
    previous=[[],[]]
    for i in range(n):
        read=[]; cache=drift=0.
        k=i in end or (i+1)%32==0
        for l in range(12):
            offset=(i//32*12+l)*19
            rec=blob[offset:offset+19]
            base=(rec[i%32//2]>>(4*(i%2)))%16
            if base>=8: base-=16
            word=int.from_bytes(rec[16:],'little')
            fine=base+.5*sum((word>>(3+5*r))%32==i%32 for r in range(word%8))
            assert P[i,l]==base and Q[i,l]==fine
            if fine!=base:
                issues=issued[l//2]
                issues.append(i)
                burst=max(burst,sum(i-r<8 for r in issues))
            d=data[i,l]
            for j in range(3):
                for state,value in ((u,base),(v,fine),(w,fine if mode or i==5 else base)):
                    state[l,j]=state[l,j]*d[j+1]+d[j+4]*(value-d[0])
                if k: er['Switch'].extend([(v[l,j]-w[l,j])**2,(u[l,j]-w[l,j])**2])
            read.append(sum(w[l,j]*d[7+j] for j in range(3)))
            if i>=27 and (i-27)%8==0:
                which=((i-27)//8)%2
                cached=hist[-16][which]
                cache+=sum(d[j+7]*cached[l,j] for j in range(3))
                for j in range(3):
                    val=hist[-16][2][l,j]
                    if len(previous[which])>=2: val-=.4*previous[which][-2][l,j]
                    drift+=d[j+4]*val
        if i>=27 and (i-27)%8==0:
            er[['Preview','Full'][which]].append((cache**2+drift**2)/24.)
            previous[which].append(hist[-16][2])
        hist.append((u.copy(),v.copy(),w.copy()))
        for j in range(6):
            z[j]=z[j]*.985+sum(read[2*j:2*j+2])/math.sqrt(2)
            er['Shared'].append(z[j]**2)
            if i==5:
                for l in (2*j,2*j+1): er['Moved'].append((read[l]+.65*z[j])**2)
        states=[*u.flat,*v.flat,*w.flat,*z]
        peak=max(peak,max(map(abs,states)))
        weight=4 if i in end else int(min(e for e in end if e>=i)-i<=3)
        er['Handoff'] += [sum(x*x for x in states)/114]*(2*weight+int(k))
        if k: mode=not mode
    for label,values in er.items():
        if ref:
            np.testing.assert_allclose(ref[label],np.mean(values),rtol=2.e-8,atol=1.e-22)
    assert abs(rep['max_excursion']-peak)<1.e-12 and peak<=h.EXCURSION_LIMIT
    assert rep['burst']==burst<=2
    print(n,'pass')
# Simultaneous issues across a tile edge. The first two expire at t=39.
for when,expected in [(38,3),(39,2)]:
    p=np.floor(data[:,:,0])
    q=p.copy()
    q[31,:2]+=.5
    q[when,0]+=.5
    assert h.replay_and_score(p,q,data,m,False)['burst']==expected
print('port window checks passed')
