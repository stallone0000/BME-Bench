from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v8.inc').read_text().replace('    width = 1.', '    width = 1.02').replace('    w = .013/(1+(snr/2.8)**5)','    w = .014/(1+(snr/2.6)**6)').replace('    ridge = np.diag([.15,.12,.20,.4,.35])','    ridge = np.diag([.3,.2,.35,.6,.6])').replace('    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), np.zeros_like(myo)],axis=1)','''    distal = sample(image, initial[1,:,None]+np.arange(5,8)).mean(1)
    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), distal-ext],axis=1)''').replace('    target[:,0] = .6*target[:,0]+.4*np.median(myo)','''    target[:,0] = .55*target[:,0]+.45*np.median(myo)
    target[:,4] = .4*target[:,4]+.6*np.median(distal-ext)''').replace('ndtr((5.5-dy)/.8)','ndtr((5-dy)/.8)').replace('.135 - .085*np.exp','.135 - .079*np.exp').replace('    outer = anchor + .25*(prop-anchor) + .32*np.median(prop-anchor)','''    # Estimate the common change in wall thickness from both surfaces.
    # Winsorize proposal errors so swapped rays have limited leverage.
    residual = hint.astype(float)-prior
    drift = np.mean(np.clip(residual[1]-slope*residual[0],-2,2))
    outer = anchor + .25*(prop-anchor) + .47*np.median(prop-anchor) + .18*drift''').replace('    b = outer + smooth(bi-outer, vi+.012, 22, .35)','    b = outer + smooth((bi-outer)*vi/(vi+.08), vi+.08, 22, .35)').replace('np.stack([inner,b]), prior)', 'np.stack([inner,b]), prior, drift)').replace('initial, prior):','initial, prior, drift):').replace('    system = stiffness + temporal*np.eye(96) + bulk','''    forecast = .8*prior+.2*ref
    forecast[1] += .22*drift
    system = stiffness + temporal*np.eye(96) + bulk''').replace('(.55*prior+.45*ref)','forecast')
p.write_text(s)
Path('repair/v11.inc').write_text(s)
