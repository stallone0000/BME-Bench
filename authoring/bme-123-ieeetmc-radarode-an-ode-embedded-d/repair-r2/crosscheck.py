"""Run offline after installing the reference solution, outside candidate grading."""
from pathlib import Path
import json
import numpy as np
import phantom as sim
from nets.ODE_solver import _forward_mechanics
from nets.decoder import _eval_bank_response
from nets.readout import cycles
from collections import Counter

limits = json.loads(Path('/tests/limits.json').read_text())
text = Path('CONTRACT.md').read_text()
grid = text.split('| Regime | R |')[1].split('\n\n')[0].splitlines()[2:]
assert len(grid) == 13
for row in grid:
    key, *numbers = [v.strip() for v in row.strip('|').split('|')]
    assert list(map(float, numbers)) == list(limits[key].values())
print('All 78 contract thresholds equal the grader thresholds.')
seeds = (719483621, 3452364507, 1311096215, 1889963327, 3578802417, 1741240232, 1852800986)
seen = set()
for seed in seeds:
    specs = sim.build_specs(seed)
    fresh = {sp.seed for sp in specs}
    assert len(fresh)==160 and not seen.intersection(fresh)
    seen.update(fresh)
    assert set(Counter(sp.family for sp in specs).values()) == {40}
    assert Counter((sp.pacing,sp.interference) for sp in specs) == {
        ('Fast','Dense'):32, ('Fast','Sparse'):32, ('Long','Dense'):48, ('Long','Sparse'):48}
for seed in [314159, 271828, 161803, 141421, 173205, 223606, 264575, 316227]:
    assert seen.isdisjoint(sp.seed for sp in sim.build_specs(seed))
print('1120 unique session seeds, disjoint from 8 calibration panels. All factorial panels balanced.')
# Recompute the transmission law independently using the full complex spectrum.
rng=np.random.default_rng(4723)
K=sim._make_kernel(rng)
freq=np.fft.fftfreq(128)
g=rng.uniform(.46,1.65,5)
tau=rng.uniform(-3,3,5)
phi=rng.uniform(-2,2,5)
H=sim.active_response_single_vib(np.fft.rfft(K[0],n=128),g,tau,phi)
for j in range(5):
    sl=slice(10*j,10*j+10)
    m=np.exp(1j*(np.sign(freq)*phi[j]-2*np.pi*freq*tau[j]))
    m[0]=np.cos(phi[j])
    m[64]=np.cos(phi[j]-np.pi*tau[j])
    resp=(np.fft.ifft(m*np.fft.fft(K[0,:,sl],n=128)).real*g[j])[...,:65]
    resp[...,[0,64]]=0
    np.testing.assert_allclose(resp,H[:,sl],atol=1e-12)
    fitted=_eval_bank_response(np.fft.rfft(K[0,:,sl],n=128),g[j],tau[j],phi[j])
    np.testing.assert_allclose(resp,fitted,atol=1e-12)
print('Full DFT, simulated and fitted receiver responses agree within 1e-12.')
# Check replay of all centers, orientations and reflected amplitudes against
# the independent mechanics implementation in the two installed heads.
original=sim._add_packet
def tap(radar,pkt,c):
    import sys
    frame=sys._getframe(1).f_locals
    key=frame['e'],frame['k']
    if key not in events:
        events[key]=(frame['g_k'],frame['p_k'],[])
    events[key][2].append((c,pkt,frame.get('gam'),frame.get('p_ref'),
                           frame['G'],frame['tau'],frame['phi'],frame['dG_bank'],frame['dtau_bank'],frame['dphi_bank']))
    return original(radar,pkt,c)
sim._add_packet=tap
echoes=0
beats=0
for sp in sim.build_specs(648725891,(1,1,1,1)):
    events={}
    kernel,stream=sim.generate_session(sp)
    kfft=sim.kernel_fft(kernel)
    L=U=0
    gap=None
    for e,epoch in enumerate(stream):
        r,s,d=epoch['truth'].T
        g=np.array([events[e,k][0] for k in range(12)])
        c0,c1,a0,a1,L,U,_=_forward_mechanics(r,s,d,g,L,U,gap)
        gap=epoch['N']-r[-1]
        for k in range(12):
            beats+=1
            _,p,packets=events[e,k]
            assert len(packets) in (2,4)
            if len(packets)==4:
                echoes+=1
                delay=packets[2][0]-c0[k]
                assert 40<=delay<=68
            for idx,(c,pkt,gamma,pr,G,tau,phi,dg,dt,dp) in enumerate(packets):
                b=idx%2
                offset=delay if idx>=2 else 0.
                assert abs(c-(c0,c1)[b][k]-offset)<1e-10
                u=np.clip(c/epoch['N'],0.,1.)
                h=sim.active_response_single_vib(kfft[b],G[b]*np.exp(dg*u),tau[b]+dt*u,phi[b]+dp*u)
                pred=(a0,a1)[b][k]*(gamma if idx>=2 else 1)*(h[0]+(pr if idx>=2 else p)*h[1])
                np.testing.assert_allclose(pkt,pred,atol=1e-11)
print('Matched all packet centers and waveforms for',beats,'beats with',echoes,'echo pairs across 48 epoch boundaries.')
rows=rng.uniform(-1,1,(160*48,3))
np.testing.assert_array_equal(cycles(rows)[:48],cycles(rows[:48]))
print('Batched and session-wise ODE readout agree exactly on 48 test rows.')
