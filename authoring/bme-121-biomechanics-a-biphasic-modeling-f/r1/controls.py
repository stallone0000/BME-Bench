from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
fit=(t/'solution/fit.py').read_text()
controls=a/'a-controls'
strong=fit[:fit.index('    # Fit all holds')]+'''    # Relative RMS on each normalized block, giving each instrument group
    # the same total weight. Reevaluate nonlinear residuals after each step.
    A=np.vstack([j/np.sqrt(len(j)) for j in jac])
    params=x.copy()
    for _ in range(3):
        rhs=np.concatenate([b/np.sqrt(len(b)) for b in base])
        delta=np.linalg.lstsq(A,-rhs,rcond=1.e-10)[0]
        params=np.clip(params*np.exp(delta@axes),
               [140,6,.8,3,.025,.30,.0013,0,.003,.003,.65],
               [280,22,3,7.5,.15,.52,.005,1,.028,.028,1.7])
        base=blocks(trajectory(case,params))
    return params


'''+fit[fit.index('def identify(case):'):]
old=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'solution/fit.py').read_text()
static=fit[:fit.index('def transfer(case,x)')]+old[old.index('def transfer(case, m)'):]+'''

def identify(case):
    if 'pulses' not in case:
        return unloaded(case)
    m,prior=unloaded(case,True)
    x=conditioning(case,m,prior)
    # Calibrate conditioning on the assay. Correct the elastic model at
    # independent loads, retaining the observed rates on the production mesh.
    return np.r_[transfer(case,x[:8]),x[8:]]
'''
for name,body in [('strong_competent_baseline',strong),('decoupled_or_static',static)]:
    path=controls/name
    (path/'fit.py').write_text(body)
    (path/'NewtonSolver.cpp').write_bytes((t/'solution/NewtonSolver.cpp').read_bytes())
bypass=controls/'standalone_bypass'
(bypass/'NewtonSolver.cpp').write_bytes((a/'b-controls/bypass.cpp').read_bytes())
(bypass/'solve.sh').write_bytes((t/'solution/solve.sh').read_bytes())
