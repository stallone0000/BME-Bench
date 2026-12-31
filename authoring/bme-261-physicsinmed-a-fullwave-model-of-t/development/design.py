from pathlib import Path
s=Path('model.py').read_text()
s=s.replace("    u = np.maximum",'''        # A reverberating trace can spoil most frequencies while a slip
        # affects one. Estimate trace quality after clipping isolated slips.
        energy = np.sum(np.minimum(r*r,16),axis=1)/np.maximum(1,valid.sum(1))
        z *= (1/(1+(energy/max(2.65,6*.76**it))**4))[:,None]
    u = np.maximum''')
for tv in [3,6,10,15]:
 Path(f'rob{tv}.py').write_text(s.replace('STEPS','17').replace('TV/',f'{tv}/'))
s=s.replace('    for it in range(STEPS):','''    # Marginalize the two sloping background planes. Each constituent
    # can have an independent compact positive excess above its plane.
    row, col = np.indices((side,side)).reshape(2,n)
    G = np.kron(np.stack([np.ones(n)*.038,(row-(side-1)/2)*.003,
                          (col-(side-1)/2)*.003],axis=1),np.eye(2))
    base = np.full(2*n,.08)
    for it in range(22):''').replace('        x = solve','''        if it >= 3:
            excess = x[:2*n]-base
            smooth = max(.023,.135*.72**(it-3))
            wt = 3.8/(smooth**2 + np.maximum(excess,0)**2)
            P = wt[:,None]*G
            R = np.linalg.inv(np.eye(6)+G.T@P)
            penalty = np.diag(wt) - P@R@P.T
            lhs[:2*n,:2*n] += penalty
            rhs[:2*n] += penalty@np.full(2*n,.08)
        x = solve''').replace("        r = (B@",'''        if it >= 3:
            base = .08+G@(R@(P.T@(x[:2*n]-.08)))
        r = (B@''').replace('TV/', '5.0/')
Path('oracle.py').write_text(s)
