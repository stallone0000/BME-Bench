from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
s=(a/'prelim2/phantom.py').read_text()
s=s.replace('    basis = normal(n, k)\n    basis /= np.linalg.norm(basis, axis=-1, keepdims=True)','''    # Locally balanced contrast modes with a small common loading.
    if edge:
        basis = normal(n,k)
        basis /= np.linalg.norm(basis,axis=-1,keepdims=True)
    else:
        frame = np.linalg.qr(normal(n//4,k,4))[0]
        modes = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3.)
        common = .014
        basis = (np.sqrt(1-common**2)*(modes @ frame[...,:3].swapaxes(-1,-2))
                 + common*frame[...,3][:,:,None,:]).reshape(b,n,k)''')
(d/'tests/phantom.py').write_text(s)
