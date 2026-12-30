bash /solution/solve.sh
sed -i '/^def decode/,/^def system/{ /^def system/!d; };s/for step in range(3)/for step in range(1)/' inverse.py
cat >> inverse.py <<'PY'
def decode(H,g):
    k=g.shape[1]
    C=np.kron(np.eye(k//4),BASIS.T/2)
    z=np.linalg.solve(C.T@H@C+.75*np.eye(3*k//4),C.T@g[...,None])
    return (C@z)[...,0].clip(-1.,1.)
PY
