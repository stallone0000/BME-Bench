from pathlib import Path
p=Path('solution/receiver.inc')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('a = a - u','a = a - 1').replace('((u[...,None]*a).sum(1)/(u*u).sum(1)[:,None])','a.mean(1)')
s=s.replace('def infer(','''def initialize(y, valid):
    # Estimate two return patterns from packet-wise common mode regressions.
    r = y.sum(-1) / np.maximum(1,valid.sum(-1))
    def accum(x):
        return x.reshape(-1,32,4,16).sum(1)
    power = accum(valid*r[...,None]**2)
    slope = accum(y*r[...,None])/(power+1)
    slope = np.clip(slope,.1,2.)
    routes = np.zeros(slope.shape[:2],int)
    table = np.empty((2,4,16))
    for j in range(4):
        m = slope[:,j]
        center = m.mean(0)
        _,_,vh = np.linalg.svd(m-center,full_matrices=False)
        label = (m-center)@vh[0] > 0
        for _ in range(6):
            for k in range(2):
                sel = label==k
                table[k,j] = (m[sel].sum(0)+center)/(sel.sum()+1)
            d = ((m[:,None]-table[:,j])**2).sum(-1)
            label = d[:,1]<d[:,0]
        routes[:,j] = label
    return routes, table


def infer(''')
i=s.index('    u = np.ones')
j=s.index('    gain =',i)
s=s[:i]+'''    routes, table = initialize(y,valid)
    beta = np.full((4,16),.9)
    contrast = np.array([0.,.48,-.22,-.26,-.31,-.24,-.29,-.35])

    def loading():
        return table[routes,bank].repeat(32,0)[...,None] + beta[...,None]*contrast

    u = loading()
    shifts = align(y,avg,valid,u@pi)
'''+s[j:]
s=s.replace('def project(design,w):','def project(design,w,load):').replace('cross = mul(w*u[...,None],mat)','cross = mul(w*load,mat)').replace('wu = w.sum(-1)*u\n        norm = (wu*u).sum(-1)+.015','wu = w*load\n        norm = (wu*load).sum((-1,-2))+.015').replace('(wu*y).sum(-1)','(wu.sum(-1)*y).sum(-1)').replace('valid[...,None]/1.8)','valid[...,None]/1.8,(u@pi)[...,None])')
s=s.replace('for it in range(9):','for it in range(12):').replace('if it in (2,6):','if it in (2,5,9):').replace('if it >= 7:', 'if it >= 10:')
i=s.index('        clean =')
j=s.index('        cost = (.5*',i)
s=s[:i]+'''        v = (ref/gain)[...,None,None]
        err = pred + v*u - (y/gain[...,None])[...,None]
        temp = max(1.15,4.-.48*it)
'''+s[j:]
i=s.index('        # Fit electrode')
s=s[:i]+'''        if it < 11:
            # Compare the two return paths using their state-marginal residuals.
            if it in (1,3,6,9):
                scores = []
                for alt in (0,1):
                    change = table[alt]-table[routes,bank].repeat(32,0)
                    alt_err = err+v*change[...,None]
                    scores.append(packet((np.minimum((alt_err**2).min(-1),5.)*valid).sum(-1)))
                routes = (scores[1]<scores[0]).astype(int)
                u = loading()
                err = pred + v*u - (y/gain[...,None])[...,None]
            # Joint regression for two intercepts and a shared loading slope.
            a = w*v*v
            b0 = -w*v*err
            den = (a*contrast**2).sum((0,3))+60.
            num = (b0*contrast).sum((0,3))+60.*(.9-beta)
            blocks = []
            for k in (0,1):
                keep = (routes==k).repeat(32,0)[...,None]
                diag = (keep*a.sum(-1)).sum(0)+50.
                cross_term = (keep*(a*contrast).sum(-1)).sum(0)
                rhs = (keep*b0.sum(-1)).sum(0)
                den -= cross_term**2/diag
                num -= rhs*cross_term/diag
                blocks.append((diag,cross_term,rhs))
            step = np.clip(num/den,-.12,.12) if it >= 2 else 0.
            beta = np.clip(beta+step,.6,1.2)
            for k,(diag,cross_term,rhs) in enumerate(blocks):
                table[k] += 1.18*(rhs-cross_term*step)/diag
            table = np.clip(table/table.mean(-1,keepdims=True),.05,2.)
            u = loading()
        G,b,cross,obs,energy = project(fields,w,u)
        x,factor = fit()
    return x[:,:8],prob[...,0].reshape(n,64).copy(),factor
'''
p.write_text(s)
