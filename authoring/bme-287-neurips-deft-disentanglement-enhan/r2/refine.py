from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'prelim.py').read_text()
s=s.replace('    z -= np.repeat(bias.reshape(1,16,2),3,-1)','''    # Calibrators can have private excursions too. A paired contrast
    # estimates that nuisance without subtracting true cortical changes.
    centered = residual - bias
    vcal = ev[:,3:14]
    tilt,_ = transient(centered[:,3:14].reshape(len(c),11,6),vcal)
    residual[:,3:14] -= tilt.reshape(len(c),11,2,3)
    wt = 1/(ev.reshape(residual.shape)+.001)
    for _ in range(2):
        robust = wt / (1+((residual-bias)/.10)**2)
        bias += ((residual-bias)*robust).sum((0,3),keepdims=True)/robust.sum((0,3),keepdims=True)
    z -= np.repeat(bias.reshape(1,16,2),3,-1)''')
s=s.replace('    for k in range(2):','    for k in range(2):')
a=s.index('    style = s +')
b=s.index('    style = style.clip')
s=s[:a]+'''    # Condition a second prior on the local strength of the event. Quiet
    # regions need stronger shrinkage than short focal suppressions. Share
    # support in time but let the two bands separate.
    amplitude = abs(content.reshape(len(s),11,6))
    nearby = np.pad(amplitude,((0,0),(1,1),(0,0)))
    support = np.maximum(amplitude,.65*np.maximum(nearby[:,2:],nearby[:,:-2]))
    support = np.maximum(support,.42*np.roll(support,3,axis=-1))
    stretch = np.clip(.27+4.3*support.reshape(len(s),-1),.32,1.8)
    local = stretch[:,:,None]*cov*stretch[:,None,:] + eye*.00055
    center = stretch*mu
    alpha = np.linalg.solve(local+offset+eye*v[...,None],(obs-center)[...,None])
    selected = center + (local@alpha)[...,0]
    content = .22*content + .78*selected
    style = s + vs/scale[:,0] * (col.T@alpha)[...,0]
    content += .045*np.minimum(content+.13,0.)
''' +s[b:]
s=s.replace('.0011*gram.trace','.0006*gram.trace').replace('.075*influence','.058*influence').replace('p-8*v-.30*field_noise','p-8*v-.10*field_noise')
(root.parents[2]/'tasks'/root.parent.name/'solution/estimator.py').write_text(s)
