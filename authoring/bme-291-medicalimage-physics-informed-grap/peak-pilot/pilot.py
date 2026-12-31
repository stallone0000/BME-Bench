from pathlib import Path
s=Path('runs-r2/prototype/locked.py').read_text()
# Use weak, smooth profile priors and a longer concentration ramp.
s=s.replace('        theta += delta','        theta += delta')
s=s.replace('1+(chi/19)**4','1+(chi/21)**5')
s=s.replace('(.215)**2','(.215)**2')
s=s.replace('(.19,','.19,') if False else s
s=s.replace('0,0,0]):','0,0,0,0]):')
s=s.replace('1/prior**2','1/prior**2')
s=s.replace('np.ones(P)','np.full(P,.82)')
Path('proposed.py').write_text(s)
