from pathlib import Path
import sys
base=Path(__file__).resolve().parents[1]
root=base.parents[1]
old=root/'easy-pool'/(base.name+'__round-0')
new=root/'tasks'/base.name
src=(old/'tests/phantom_gen.py').read_text()
src='"""Rotational DSA with detector persistence, charge trailing and competing contrast fronts."""\n'+src[src.index('import hashlib'):]
src=src[:src.index('REGIME_SPECS =')] + '''SEED = 9135207

def protocol(name, frames, arc, duration, delay, compact, jumps, mode, dual):
    return dict(id=name, F=frames, arc_deg=arc, pitch_amp=(.14,.26),
                noise_sigma=(.018,.026), bg_std=(.012,.019),
                line_count=(1,3), line_amp=(.065,.155), motion_amp=(.62,.98),
                jump_count=jumps, r_spread=.245, duration=duration, delay=delay,
                compact_scale=compact, thin_extra=2, focal_attenuation_branches=4,
                unnormalized_quat=True, nonuniform_time=True, mode=mode, dual=dual)

REGIME_SPECS = [
    protocol("persistence",20,(174,205),.135,.14,1.,(1,2),0,3),
    protocol("readout",19,(150,178),.15,.13,1.,(2,4),1,4),
    protocol("collateral",18,(176,200),.115,.16,.97,(1,3),2,7),
    protocol("short_arc",17,(125,148),.14,.14,.91,(2,3),3,5),
]


''' + src[src.index('def _seed_for'):]
src=src.replace('bme254-roleb-v2','{SEED}').replace('use_lognorm = (b % 5 == 0)','use_lognorm = rng.random() < .27')
src=src.replace('    return P, knots','''    # A distal collateral supplies an independent, counterpropagating front.
    for b in rng.choice(np.arange(3,B), spec["dual"], replace=False):
        seg = P[b*L:(b+1)*L]
        x = x_s[:,None]
        switch = rng.uniform(.25,.82)
        w = rng.uniform(.06,.17)
        fraction = rng.uniform(.65,1.) / (1 + np.exp((switch-x)/w))
        arrival = rng.uniform(.45,.85) + rng.uniform(.11,.25)*(1-x)
        d = (knots-arrival)/rng.uniform(.082,.155)
        pulse = np.exp(-.5*(d/np.where(d>0,1.45,.88))**2)
        seg[:] = (1-fraction)*seg + fraction*pulse*rng.uniform(.21,.43)
    return P, knots''')
src=src.replace('def generate_study(','''def detector(rng, frames, mode):
    F = len(frames)
    # Independent electronics state changes and drift in the two channels.
    def path(n, upper_first):
        edges = np.r_[0, np.sort(rng.choice(np.arange(3,F-2), n, replace=False)), F]
        x = np.empty(F)
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            level = rng.uniform(.29,.43) if upper_first ^ bool(i%2) else rng.uniform(.04,.16)
            x[a:b] = level + np.linspace(0,rng.uniform(-.05,.05),b-a)
        return np.clip(x+rng.normal(0,.009,F), .02,.46)
    lag = path([2,1,2,3][mode], mode in (0,3))
    tail = path([1,2,3,2][mode], mode in (1,3))
    smear = np.zeros_like(frames)
    for j,w in enumerate((.45,.33,.22),1):
        smear[:,:,j:] += w*frames[:,:,:-j]
    signal = frames + tail[:,None,None]*(smear-frames)
    prev = np.zeros_like(frames[0])
    for i in range(F):
        signal[i] += lag[i]*(prev-signal[i])
        prev = signal[i]
    return signal


def generate_study(''')
src=src.replace('_add_nuisances(rng, clean_acq, spec)','_add_nuisances(rng, detector(rng, clean_acq, spec["mode"]), spec)')
(new/'tests/phantom_gen.py').write_text(src)
s=(old/'tests/verifier.py').read_text()
s='"""Offline reconstruction verification with independent clean rerendering."""\n'+s[s.index('import argparse'):]
s=s[:s.index('REGIME_LIMITS_GE18 =')]+'''CAPS = [POOLED_LIMITS]*4
STUDIES_PER_REGIME = 28
'''+s[s.index('MAX_RSS_MB ='):]
s=s.replace('REGIME_LIMITS_GE18 if F_reg >= 18 else REGIME_LIMITS_LT18','CAPS[r_idx]').replace('all 12 hidden regimes x 10 independent studies = 120 studies','four acquisition protocols').replace('all 120 studies','the full suite').replace('all 12 regimes','all regimes')
s=s.replace('            if resp_api.get','            total_stdout_bytes = max(total_stdout_bytes, int(resp_api.get("stdout_bytes", 0)))\n            if resp_api.get')
s=s.replace('np.allclose(resp_api[','same(resp_api[').replace('                api_ok = (','                def same(a,b,**kwargs):\n                    return a.shape == b.shape and np.allclose(a,b,**kwargs)\n                api_ok = (')
s=s.replace('    excess = np.maximum(P_pred[low_mask] - P_true[low_mask], 0.0)','    excess = P_pred[low_mask] - P_true[low_mask]').replace('spurious_err','quiet_err')
(new/'tests/verifier.py').write_text(s)
