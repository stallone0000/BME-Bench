"""Freeze abstract morphology strata before inferring any panels."""
import random,sys,subprocess
from grader import solve_patient_ref, load_exact_lib, eval_batch_ref
from workloads import gen_tree_from_seed
from grader import extract_witnesses
import numpy as np
subprocess.run(['g++','-O3','-shared','-fPIC','/tests/exact_engine.cpp','-o','/tmp/exact.so'],check=True)
lib=load_exact_lib('/tmp/exact.so')
rng=random.Random(int(sys.argv[1]))
bank=[]
for r in range(6):
    tried=0
    for j in range(5):
        seeds=[]
        for i in range(24):
            while True:
                tried+=1
                s=rng.randrange(1,2**46)
                a=gen_tree_from_seed(r*2+i%2,s)
                wc,ws=extract_witnesses(a)
                if set(ws)!=set(range(len(a['O']))) or not (set(range(len(a['parent'])))-set(a['parent'])<=set(wc)):continue
                if not np.allclose(np.sum(a['U'],1),1):continue
                try: sol=solve_patient_ref(lib,a,5000)
                except AssertionError: continue
                H=len(sol['z'])
                if not (320<=H<=3500):continue
                if np.all(sol['mcs']==sol['mcs'][0]):continue
                if r==1 and i%3==0 and not eval_batch_ref(lib,a,sol['z'])[1].any():continue
                seeds.append(s)
                break
        bank.append(seeds)
        print(r,j,tried,flush=True)
with open('/logs/verifier/bank.py','w') as f:
    print('SEEDS = [',file=f)
    for row in bank:print('    '+repr(row)+',',file=f)
    print(']',file=f)
