"""Off-image consistency tests of the frozen suite and its thermal memory."""
import tempfile
from pathlib import Path
import numpy as np
import verify as v
from inverse import thermal_step


def scalar_flux(case,packet,theta,truth):
    capacity = case['capacity']
    energy = capacity * theta
    for b in range(3):
        for q in range(4):
            energy += case['absorption']*packet['dwell'][b,q]*truth[b,q]**2
    expected = energy.sum()*case['retain']
    for step in range(3):
        theta=energy/capacity
        for i in np.ndindex((12,)*3):
            for axis in range(3):
                if i[axis]==11:
                    assert case['conductance'][(axis,)+i]==0
                    continue
                j=list(i)
                j[axis]+=1
                j=tuple(j)
                flux = case['conductance'][(axis,)+i]*(theta[i]-theta[j])
                energy[i]-=flux
                energy[j]+=flux
    assert np.isclose(expected,(energy*case['retain']).sum(),rtol=1e-13,atol=1e-13)
    return energy*case['retain']/capacity


with tempfile.TemporaryDirectory() as tmp:
    model=v.load_isolated_reference_net(Path(tmp))
    assert sum(x.numel() for x in model.parameters())==93980
    err=0.
    for name in v.REGIMES:
        _,K,stream=v.generate_session(model,name,101)
        prev=np.zeros((12,)*3)
        hist=[]
        discarded=[]
        for i,(pkt,state,p,heat) in enumerate(stream):
            assert int(pkt["epoch"])==i
            if not i:
                ep0=pkt
            else:
                assert np.all(abs(pkt["fringe"]) <= np.pi)
            assert abs(state[:16].mean())<1.e-12
            assert 0<p.max()<2 and heat.min()>=0
            pressure=np.abs((pkt['drive']*np.exp(v.F_MHZ[:,None,None]*(2j*np.pi*state[:16]+state[16:]/.4)))@K.transpose(0,2,1))
            assert np.allclose(pressure.reshape(p.shape),p,atol=1.e-13,rtol=0.)
            check1=scalar_flux(ep0,pkt,prev,p)
            check2=thermal_step({**ep0,**pkt},prev,K,state[:16],state[16:])
            for test in check1,check2:
                err=max(err,np.max(np.abs(test-heat)))
            hist.append((pkt,p))
            if 2<=i<8:
                short=np.zeros_like(prev)
                for short_packet,field in hist[-2:]:
                    short=v.heat_update(ep0,short_packet,field,short)
                diff=ep0['gain']@(np.tanh(ep0['windows']@heat.ravel()/.55)-np.tanh(ep0['windows']@short.ravel()/.55))
                discarded.append(np.linalg.norm(2j*np.pi*.4*diff[:16]+diff[16:])/4)
            prev=heat
        assert len(hist)==9
        print(name, 'mean 400 kHz log-response error from discarding all but last two true blocks',np.mean(discarded))
    print('36 blocks, largest temperature discrepancy in K',err)
    assert err<1.e-12
