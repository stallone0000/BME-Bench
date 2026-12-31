from pathlib import Path
s=Path('pilots/base/model.py').read_text()
s=s.replace('norm, features, tissue_map, mat):','norm, features, tissue_map, mat, initial):')
s=s.replace('for sweep in range(3):','for sweep in range(4):')
s=s.replace('                if old != j:', '''                if sweep == 0:
                    j = initial[i, slot]
                    if j < 0 or norm[i,j] < .055:
                        break
                    if j >= width and occupied[(j-width)//16]:
                        continue
                if old != j:''').replace('if sweep and count < 2:', 'if sweep > 1 and count < 2:')
s=s.replace('penalty = .26 if k < width else .29','''amp = abs(corr[k]/d)
                    if k < width:
                        penalty = .176 + .15*max(1.45-amp,0.)**2
                    else:
                        penalty = .38 + .26*max(1.15-amp,0.)**2 + .32*max(amp-2.83,0.)**2''')
s=s.replace('if old < 0:\n                        break','if old < 0 and slot >= count:\n                        continue')
s=s.replace('        costs[i] = .26*count + np.dot(r,values[i])','        costs[i] = .21*count + np.dot(r,values[i])')
baseline=Path('strong_competent_baseline/survival.py').read_text()
start=baseline[baseline.index('    offset,mat,tech'):baseline.index('    a = y-coef@dictionary')]
s=s.replace('def decode(x, bio, model):','''def initialization(x,bio,model):
'''+start+'''    order = np.argsort(-np.abs(coef),axis=1)[:,:12]
    return np.where(np.take_along_axis(np.abs(coef),order,axis=1)>.53,order,-1)


def decode(x, bio, model):
    init = initialization(x,bio,model)
''').replace('norm,basis,bio,mat)','norm,basis,bio,mat,init[sl])')
Path('model.py').write_text(s)
