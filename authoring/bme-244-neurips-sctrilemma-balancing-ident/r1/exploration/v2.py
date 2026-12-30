from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]/'tasks'/here.parent.name
s=(here/'v1.py').read_text()
s=s.replace('    # Normalized distorted mixture','''    # Matrix-specific shifts in both technical responses shared by
    # technical replicates of one specimen.
    matrix = unit_rows(rng.normal(size=(B//2,2,G)))
    log_response += .43*np.einsum("ij,ijg->ig",signed,matrix[block//2])
    # Normalized distorted mixture''')
s=s.replace('REPS = 9','REPS = 7').replace('9 independent cohorts = 54','7 independent cohorts = 42').replace('all 54','all 42')
s=s.replace('.137, 6.85','.110, 6.85')
(root/'tests/run_eval.py').write_text(s)
s=(here/'v1.sh').read_text()
s=s.replace('        offset = effects[group]','        local = np.zeros((B,ng))\n        unit = (block//2)*4\n        offset = effects[group]',1)
s=s.replace('        def starts():','''        def update_local(score,info):
            # Local responses for the two technical factors add in log space.
            # Pool across replicate blocks. Opposite corners of the mixture
            # have opposite shifts, with signs determined by spectral centers.
            idx = unit+group%4
            grad = aggregate(score,idx,2*B).reshape(-1,4,ng)
            mass = aggregate(info,idx,2*B).reshape(-1,4,ng)
            for c in range(2):
                e = effects[4*c:4*c+4]
                opp = max([[1,0,3,2],[2,3,0,1],[3,2,1,0]],
                          key=lambda j: ((e-e[j])**2).sum())
                pairs = np.arange(c,B//2,2)
                g = grad[pairs]
                w = mass[pairs]
                u = local.reshape(-1,4,ng)[pairs]
                step = (g-g[:,opp]-4*u)/(w+w[:,opp]+4)
                u += .62*step.clip(-1,1)
                u -= u.mean(2,keepdims=True)
                local.reshape(-1,4,ng)[pairs] = u

        def starts():''').replace('local = np.zeros((B,ng))','local = np.zeros((2*B,ng))')
s=s.replace('                    offset = effects[group]','                    update_local(score,info)\n                    offset = effects[group]+local[unit+group%4]')
s=s.replace('effects[4*cond+k],1)','effects[4*cond+k]+local[unit+k],1)').replace('            offset = effects[group]\n','            offset = effects[group]+local[unit+group%4]\n')
s=s.replace('.63*adj','.49*adj').replace('.58*shift','.47*shift')
(root/'solution/solve.sh').write_text(s)
