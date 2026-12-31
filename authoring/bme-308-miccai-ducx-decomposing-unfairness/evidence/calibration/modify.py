from pathlib import Path
import sys
task=Path(sys.argv[1])
p=task/'tests/cohort.py'
s=Path('v1_cohort.py').read_text().replace('dose = np.exp(.27*norm()+.11*phase)','''# Four gain zones of a binned panel with independent readout drift.
    gain = norm(n,2,2)
    gain -= gain.mean((1,2),keepdims=True)
    dose = np.exp(.19*norm()+.11*phase+.57*gain.repeat(10,1).repeat(10,2))''').replace('1.12*dose','(1.29+.52*(air-1))*dose')
p.write_text(s)
p=task/'solution/estimate.py'
s=Path('v1_estimate.py').read_text()
s=s[:s.index('    def deflate')] + '''    # Estimate four local noise powers in anatomical null spaces. Estimate
    # structure independently in each block to avoid leakage from noisy zones.
    center = x.mean(0)
    x,y = x-center,y-center
    parts = np.arange(400).reshape(2,10,2,10).transpose(0,2,1,3).reshape(4,100)
    cost = np.zeros((b,n,n))
    for idx in parts:
        A = x[:,idx]
        B = y[:,idx]
        M = modes[idx]
        Q,R = np.linalg.qr(M)
        Q = Q[:,abs(R.diagonal())>.01]
        A = A-(A@Q)@Q.T
        B = B-(B@Q)@Q.T
        _,U = np.linalg.eigh(A.T@A)
        U = U[:,:80]
        var = (((B@U)**2).sum(1)-((A@U)**2).sum(1).mean())/(80-Q.shape[1])
        A,B = [a.reshape(b,n,-1) for a in (A,B)]
        delta = (A*A).sum(2)[:,None,:]-2*B@A.transpose(0,2,1)
        cost += delta/np.maximum(.055,var.reshape(b,n,1))
    return -.5*cost
''' + s[s.index('\ndef marker'):]
p.write_text(s)
