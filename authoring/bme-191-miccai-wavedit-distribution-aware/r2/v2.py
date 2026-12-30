from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'v1.sh').read_text().replace("1.004","1.0035")
i=s.index('    basis = np.ones')
j=s.index('    dt = OFFSET',i)
s=s[:i]+'''    # Local radial interpolation with a constant trend. The initial
    # risk relaxation requires a shorter correlation length.
    n = np.array(nodes)
    scale = 0.72 + 0.30*min(1., max(0., b-2.0))
    def kernel(x):
        return np.exp(-0.5*((x[:,None]-n)/scale)**2)
    matrix = kernel(n) + 1.e-10*np.eye(len(n))
    ones = np.ones((len(n),1))
    system = np.block([[matrix, ones], [ones.T, np.zeros((1,1))]])
    target = np.c_[kernel(pos), np.ones(len(pos))]
    basis = np.linalg.solve(system, target.T).T[:,:-1]
'''+s[j:]
s=s.replace('modes, risks = [], []','modes, risks, variances = [], [], []').replace('        risks.append','        variances.append(logs)\n        risks.append')
s=s.replace('    return t, measure, torch.from_numpy(basis), width, torch.tensor(np.array(relax))','''    return (t, measure, torch.from_numpy(basis), width, torch.tensor(np.array(relax)),
            torch.tensor(np.stack([measure*r*np.exp(-r*age)/(1.006-t) for r in (10.,1.75)])))''').replace('width, relax = weights','width, relax, _ = weights')
s=s.replace('    for i, u in enumerate(grid):','    path = [op.y0]\n    for i, u in enumerate(grid):').replace('            anchor += 1','            path.append(state[0])\n            anchor += 1').replace('        state = step(grid[anchor], right, state, 7)','        state = step(grid[anchor], right, state, 7)\n        path.append(state[0])')
s=s.replace('    return middle, op.x', '''    # Reintegrate the confidence source using the corrected trajectory.
    # Preserve the exact velocity scales inside the nonlinear score.
    h, l = torch.zeros_like(z0), probe.carry
    edges = (*grid[:-1],clock(1.))
    for i,(a,b) in enumerate(zip(edges,edges[1:])):
        j = min(max(i-3,0),budget-8)
        sel = slice(j,j+8)
        times, _, basis, width, _, w = weights(a,b,grid[sel])
        t = torch.from_numpy(times).view(-1,1,1,1,1,1,1)
        r2 = (1-t).square() + t.square()*op.var
        u = mix(basis, path[sel])
        delta = mix(basis, modes[sel])
        s = mix(basis, variances[sel])[...,None,None,None]
        speed = ((t*op.var - (1-t))*u/r2.sqrt() + (1-t)*op.s*delta/r2)
        v = native((op.line + mv(op.U,speed)).flatten(0,1)).view(len(times),*mu.shape)
        e = (-s).exp()*(v-mu).square()
        fast, slow = (w @ (e/(1+e)).flatten(1)).view(2,*mu.shape)
        eh, el = math.exp(-10*width), math.exp(-1.75*width)
        l = el*l + spread((1.75*(el-eh)*h + 10*slow - 1.75*fast)/8.25)
        h = eh*h + fast
    return middle, op.x''')
(p/'v2.sh').write_text(s)
