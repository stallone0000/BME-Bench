from pathlib import Path
p=Path("tests/phantom.py")
s=p.read_text().replace('inner = np.einsum("noij,no->nij",m[:,:4],a[:,:4])','''kidney = m[:,1]*a[:,1,None,None]
        inner = np.maximum(0, np.einsum("noij,no->nij",m[:,:4],a[:,:4])-kidney)''').replace('field = shift(inner,dy+breath,dx)+shift(fixed,dy,dx)','''renal_motion = rng.integers(-r,r+1,size)
        field = shift(inner,dy+breath,dx)+shift(fixed,dy,dx)+shift(kidney,dy+renal_motion,dx)''')
p.with_suffix(".new").write_text(s)
p=Path('solution/recovery')
s=p.read_text()
s=s[:s.index('    dy = np.arange')]+'''    # The two abdominal groups can move differently. Cache cross-products
    # of translated templates. A single small Gram matrix then supports
    # every combination of axial offsets.
    dy = np.arange(-2,3)
    bank = np.concatenate([np.roll(fields[:,:4],d,axis=2) for d in dy]+[fields[:,4:]],1)
    bank = bank.reshape(n,23,-1)
    cross = bank @ bank.transpose(0,2,1)
    j,l = np.mgrid[:5,:5].reshape(2,-1)
    indices = np.stack([4*j,4*l+1,4*j+2,4*j+3,0*j+20,0*j+21,0*j+22],-1)
    gram = cross[:,indices[:,:,None],indices[:,None,:]].astype(float)
    rhs = np.empty((n,25,25,7),dtype=float)
    for part in range(7):
        offset = dy[l] if part==1 else dy[j] if part<4 else np.zeros_like(j)
        rhs[:,:,:,part] = dots[:,part,(gy+offset[:,None]+4)*5+gx+2]
'''+s[s.index('    gram +='):]
s=s.replace('breath = dy[choice//25]','breath = dy[j[choice//25]]\n    kidney = dy[l[choice//25]]').replace('    coef = fit[','    A[:,1:2] = move(fields[:,1:2],r+kidney,c)\n    coef = fit[')
p.with_suffix('.new').write_text(s)
