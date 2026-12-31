from pathlib import Path
r=Path(__file__).parent
s=(r/'alternating_pilot/spatial.inc').read_text()
s=s.replace('        for step in range(12):','''        # Estimate both artifact monitors jointly with the source currents.
        # Use the conditional block information for each channel and interval.
        size = u.size + 2*n*m
        def monitors(b):
            return b[0][:,index_seg]*aux[0] + b[1][:,index_seg]*aux[1]
        def split(v):
            return v[:u.size], v[u.size:].reshape(2,n,m)
        for step in range(14):''')
s=s.replace('                return adjoint(G*weights*(d-A*reference(d)))[0]', '''                e = weights*(d-A*reference(d))
                return np.concatenate([adjoint(G*e)[0],total(aux[0]*e).ravel(),total(aux[1]*e).ravel()])''').replace('                return v + back(G*observe(v))','''                a,b=split(v)
                return back(G*observe(a)+monitors(b))+np.r_[a,10*b.ravel()]''')
s=s.replace("            def precondition(v):\n                return np.einsum('kij,kj->ki', blocks, v.reshape(root.shape)).ravel()\n            op = LinearOperator((root.size,root.size),", """            mon_inv=1/(10+np.stack([total(weights*x0*x0) for x0 in aux]))
            def precondition(v):
                a,b=split(v)
                return np.r_[np.einsum('kij,kj->ki', blocks, a.reshape(root.shape)).ravel(), (mon_inv*b).ravel()]
            op = LinearOperator((size,size),""")
s=s.replace('            u, _ = cg(op,back(x-pickup(params)),x0=u,M=M,maxiter=45,rtol=1e-6)\n            if step==11:', '''            v, _ = cg(op,back(x),x0=np.r_[u,params[2:].ravel()],M=M,maxiter=36,rtol=1e-6)
            u, params[2:] = split(v)
            if step==13:''')
(r.parent/'a-controls/strong_competent_baseline/spatial.inc').write_text(s)
