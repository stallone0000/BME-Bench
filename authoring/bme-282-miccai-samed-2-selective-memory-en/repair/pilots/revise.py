from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v6.inc').read_text()
s=s.replace('    width = 1.', '    width = 1.05').replace('    w = .004/(1+(np.mean(abs(target[:,2]))/.24)**4)','''    noise = np.median(abs(np.diff(image[:,:9],axis=1)))
    snr = np.mean(abs(target[:,2]))/max(noise, .01)
    w = .012/(1+(snr/3.5)**4)''').replace('(.65*prior+.35*ref)','(.75*prior+.25*ref)').replace('    ridge = np.diag([.15,.12,.25,.4,.3])','    ridge = np.diag([.3,.15,.18,.65,.55])').replace('    target[:,0] = .6*target[:,0]+.4*np.median(myo)','''    target[:,0] = .65*target[:,0]+.35*np.median(myo)''').replace('scale = .13 - .067*ndtr(-dx)*(err<0)','scale = .14 - .065*ndtr(-dx-1)*(err<0)').replace('dx/10, np.maximum','np.minimum(dx,0)/8, np.maximum').replace('    for _ in range(3):','    for _ in range(3):').replace('    pap = 1/(1+(np.maximum(drop,0)/.075)**3)','    pap = 1/(1+(np.maximum(drop,0)/.12)**3)').replace('    image = gaussian_filter1d(image, .62','    image = gaussian_filter1d(image, .72')
p.write_text(s)
Path('repair/v7.inc').write_text(s)
