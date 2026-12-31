from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/adapter.inc'
s=Path('repair/v5.inc').read_text()
s=s.replace('    width = 1.05','''    width = 1.
    noise = np.median(abs(np.diff(image[:,:9],axis=1)))
    image = gaussian_filter1d(image, .68, axis=0, mode='wrap')''').replace('    w = .012/(1+(np.mean(abs(target[:,2]))/.24)**4)','''    snr = np.mean(abs(target[:,2]))/max(noise, .01)
    w = .013/(1+(snr/2.8)**5)''').replace('(.4*prior+.6*ref)','(.55*prior+.45*ref)').replace('    ridge = np.diag([.035,.03,.04,.46,1.])','    ridge = np.diag([.15,.12,.20,.4,.35])').replace('ndtr((4.-dy)/.7)','ndtr((5.5-dy)/.8)').replace('np.maximum(dy-1.5,0)/3','np.maximum(rad-initial[1,:,None]-2,0)/3').replace('                weight = window/(1+(err/.14)**2)','''                # At the blood-wall transition, dark occlusion is more
                # likely than a positive intensity outlier.
                scale = .135 - .085*np.exp(-.5*(dx+.5)**2)*(err<0)
                weight = window/(1+(err/scale)**2)''').replace('    inner = r0 + smooth(ai-r0, wi+.012, 6, .14)','    inner = r0 + smooth(ai-r0, wi+.012, 12, .14)')
p.write_text(s)
Path('repair/v8.inc').write_text(s)
