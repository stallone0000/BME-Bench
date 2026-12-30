import numpy as np, sys
sys.path[:0]=['/workspace','/tests']
import inference as inf, synth_regimes as gen, run_verifier as checker
old=inf.polish
orig=gen._generate_devices
def devices(*args):
    global truewire
    truewire=orig(*args)
    return truewire
gen._generate_devices=devices
def check(diff, wires, comps, noise):
    old(diff,wires,comps,noise)
    print([len(part) for part in comps])
    print("rms",np.round(np.mean((wires-truewire)**2,(1,2))**.5,2))
    print("max",np.round(abs(wires-truewire).max((1,2)),1))
inf.polish=check
for r,i in [(5,4000000),(11,4000000)]:
    c,gt=gen.generate_study(r,i)
    out=inf.predict_sequence(c)
    print(checker._compute_metrics(c,*out[3:],gt))
    print("shift",np.linalg.norm(out[2]-gt["shift"],axis=1).round(2))
    print('q',gt['q'],out[0])
