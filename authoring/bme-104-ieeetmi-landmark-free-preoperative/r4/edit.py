from pathlib import Path
import os
t=Path(os.environ['t'])
p=t/'tests/views.py'
s=p.read_text().replace('def sequence(i):','''SEED = 718419

def susceptibility(i, loads):
    # Resolve the two loading directions even under phase wrapping.
    from itertools import product
    shifts = 2*np.pi*np.array([k for k in product((-1,0,1), repeat=3) if any(k)])
    rng = np.random.default_rng([SEED,i,41])
    while True:
        Q = Rotation.random(random_state=rng).as_matrix()[:,:2]
        response = 4.25*loads[:2]@Q.T
        alternatives = response[:,None,:]+shifts
        if np.min(abs(norm(alternatives,axis=2)-4.25)) >= .60:
            return Q

def sequence(i):''').replace('718419+103','SEED+103').replace('    rows,cols=', '    Q=susceptibility(i,loads)\n    rows,cols=').replace('    for e,(l','    preload=np.zeros(2)\n    for e,(l').replace('phi+=2.1','phi+=4.25*Q@(l[:2]-preload)+2.1').replace('        R=Rotation','        preload=l[:2]\n        R=Rotation')
p.write_text(s)
p=t/'solution/fit.py'
s=Path('r4/previous-oracle/fit.py').read_text()
s=s.replace('def solve(frame,initial):','''def calibrate(probes, loads):
    # Each unit-load response lies on a known sphere modulo full turns.
    from itertools import product
    turns = 2*np.pi*np.array(list(product((-1,0,1),repeat=3)))
    diff = np.angle(np.exp(1j*(probes[1:]-probes[0])))
    options = diff[:,None,:] + turns
    error = abs(np.linalg.norm(options,axis=2)-4.25)
    response = options[np.arange(2),error.argmin(1)]
    # Project onto an orthogonal pair, then re-estimate the unloaded phase.
    u,_,vt = np.linalg.svd(loads.T@response,full_matrices=False)
    coupling = 4.25*u@vt
    angles = probes.copy()
    angles[1:] -= loads@coupling
    return np.angle(np.exp(1j*angles).sum(0)),coupling


def solve(frame,initial):''').replace('global wave_sum, shift','global probes, shift, origin, coupling').replace('wave_sum = np.zeros(3,complex)','probes = []').replace('        # Transport the circular mean of the three probe estimates.\n        x = x + .055*np.sin(phase + np.angle(wave_sum) + shift)','        offset = frame["past_load"][-1]@coupling\n        x = x + .055*np.sin(phase + origin + shift + offset)').replace('        wave_sum += (a + 1j*b)*np.exp(-1j*shift)','''        probes.append(np.arctan2(b,a)-shift)
        if len(probes)==3:
            origin,coupling = calibrate(np.array(probes),frame["past_load"])''')
p.write_text(s)
