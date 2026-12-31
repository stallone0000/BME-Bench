import sys
from pathlib import Path
s=Path('v3.sh').read_text()
s=s.replace('    q = quality.transpose', '''    # Estimate a repeatable extracerebral transient field. Null the known
    # spatial patterns first, then recover the component in their span from
    # cross-covariances. Downweight isolated changes and background rhythm.
    dx = xb[:,2:]-xb[:,:-2]
    dx = dx.reshape(-1,8)
    proj = np.eye(8)-A@np.linalg.pinv(A)
    perp = dx@proj
    power = np.linalg.norm(perp,axis=1)
    coherence = np.abs(dx).max(1)/(np.linalg.norm(dx,axis=1)+.1)
    keep = (power>np.percentile(power,90)) & (coherence<.82)
    cov = perp[keep].T@perp[keep]
    u = np.linalg.eigh(cov)[1][:,-1]
    drive = dx@u
    ids = keep & (abs(drive)>np.percentile(abs(drive),94))
    if ids.sum()>12:
        ratios = dx[ids]/drive[ids,None]
        direction = np.median(ratios,axis=0)
        for _ in range(3):
            resid = np.linalg.norm(ratios-direction,axis=1)
            direction = np.average(ratios,axis=0,weights=1/(.08+resid**2))
        A = np.column_stack((A,direction))
    q = quality.transpose''')
s=s.replace('[.025,.025,.035]','[.035,.035,.035,.04][:A.shape[1]]').replace('mag*1.047','mag*1.02').replace('5.3**2','6.4**2').replace('jump/91','jump/110').replace('err/26','err/19').replace('power/850','power/720')
Path(sys.argv[1]).write_text(s)
