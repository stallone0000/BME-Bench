from pathlib import Path
import sys
s=(Path(sys.argv[1])/'solution/solve.sh').read_text()
a=s.index('    def pair(f):')
b=s.index('    for it in range(7):',a)
s=s[:a]+s[b:]
s=s.replace('maps = pair(', 'maps = render(')
a=s.index('        c1,j1')
b=s.index('        past,K',a)
s=s[:a]+'''        curr,J = template(p[:,:6],x,y,True)
'''+s[b:]
s=s[:s.index('    return encode(*recover')]+'''    # Match the zeroth, first and second moments of each moving component.
    f = current.reshape(-1,6)
    c,s = np.cos(f[:,4]),np.sin(f[:,4])
    rot = np.stack([c,-s,s,c],1).reshape(-1,2,2)
    axes = rot*f[:,None,2:4]
    cov = axes@axes.transpose(0,2,1)+stroke[:,:,None]*stroke[:,None,:]
    var,vec = np.linalg.eigh(cov)
    broadened = f.copy()
    broadened[:,2:4] = np.sqrt(var[:,::-1])
    broadened[:,4] = np.arctan2(vec[:,1,1],vec[:,0,1])
    ratio = f[:,2:4].prod(1)/broadened[:,2:4].prod(1)
    broadened[:,5] *= ratio
    fit,prob = recover(images,broadened.reshape(current.shape),prior,ghost,gain,stroke)
    # Conserve signal and shrink uncertain deconvolved shapes toward calibration.
    fit = fit.reshape(-1,6)
    f[:,:2] = fit[:,:2]
    f[:,2:4] *= (fit[:,2:4]/broadened[:,2:4])**.4
    f[:,5] = fit[:,5]*fit[:,2:4].prod(1)/f[:,2:4].prod(1)
    return encode(f.reshape(current.shape),prob)

PY
'''
Path('../a-controls/strong_competent_baseline/run.sh').write_text(s)
