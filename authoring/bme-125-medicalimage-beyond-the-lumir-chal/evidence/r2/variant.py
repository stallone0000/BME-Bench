from pathlib import Path
s=Path('original.py').read_text().replace('from scipy.fft import dctn, idctn','')
s=s[:s.index('    # Neumann')]+'''    # Free boundary modes of a discrete third-derivative penalty.
    basis, frequencies = [], []
    for n,h in zip(size,spacing):
        d = np.diff(np.eye(n), n=3, axis=0)
        eig, q = np.linalg.eigh(d.T@d)
        basis.append(q.astype('f'))
        frequencies.append(np.cbrt(eig.clip(0))*(4/h)**2)
    freq = sum(np.ix_(*frequencies)).astype('f')
    def transform(x, inverse=False):
        for axis, q in enumerate(basis,1):
            x = np.moveaxis(np.moveaxis(x,axis,-1) @ (q.T if inverse else q),-1,axis)
        return x
'''+s[s.index('    fine = False'):]
s=s.replace('idctn(dctn(load.numpy(),axes=(1,2,3))*smooth,axes=(1,2,3))','transform(transform(load.numpy())*smooth, True)')
for name,power in [('free',1),('hard',4),('stiff',12)]:
 Path(name+'.py').write_text(s.replace('reg = stiffness',f'reg = {power}*stiffness'))
