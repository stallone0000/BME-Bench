from pathlib import Path
home=Path(__file__).resolve().parent
s=(home/'development/slow.sh').read_text()
i=s.index('    T = J.T')
s=s[:i]+'''    # Compile the geometry once. Each element of the upper triangular
    # normal matrix receives contributions only from rays crossing both
    # unknowns. Reweighting changes the tiny spectral blocks alone.
    J.eliminate_zeros()
    J.sort_indices()
    T = J.T.tocsr()
    size = J.shape[1]
    ray, slot = np.divmod(np.repeat(np.arange(5*m),np.diff(J.indptr)),5)
    count = np.bincount(ray,minlength=m)
    start = np.cumsum(count)-count
    left = np.repeat(np.arange(ray.size),count[ray])
    right = start[ray[left]] + np.arange(left.size) - np.repeat(
        np.cumsum(count[ray])-count[ray],count[ray])
    keep = J.indices[left] <= J.indices[right]
    left, right = left[keep], right[keep]
    element = J.indices[left]+size*J.indices[right]
    block = ray[left]*25+slot[left]*5+slot[right]
    normal = sp.csr_matrix((J.data[left]*J.data[right],(element,block)),
                           shape=(size*size,25*m))
'''+s[s.index('    z = np.ones_like(y)'):]
s=s[:s.index('        blocks = ')] + '''        lhs = (normal@(BT@B).ravel()).reshape(size,size).T
''' + s[s.index('        rhs = T@'):]
s=s.replace('lhs.flat[::lhs.shape[0]+1] += prior','lhs.T.ravel()[::size+1] += prior').replace('cho_factor(lhs,check_finite=False)','cho_factor(lhs,overwrite_a=True,check_finite=False)')
(home/'fast.sh').write_text(s)
