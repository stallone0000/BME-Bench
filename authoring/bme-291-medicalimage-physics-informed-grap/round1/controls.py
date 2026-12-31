from pathlib import Path
from shutil import copyfile
src=Path('../../tasks')/Path.cwd().name/'solution'
strong = Path('a-controls/strong_competent_baseline')
bypass = Path('a-controls/standalone_bypass')
for dest in (strong,bypass):
    copyfile(src/'background.py',dest/'background.py')
    copyfile(src/'solve.sh',dest/'install.sh')
s=(src/'reconstruct.py').read_text()
# Full solver behind an independent entry point. No change to numerical work.
(bypass/'standalone.py').write_text(s.replace('def reconstruct(', 'def standalone(')+'''

def estimate(data):
    offset = background(data)
    u = standalone(data, data.measure-offset[:,None,:])
    return u, *diagnostics(data,u)
''')
p=bypass/'install.sh'
p.write_text(p.read_text().replace('cat "$src/reconstruct.py" >> transforms/fem.py','cat "$src/standalone.py" >> main.py'))
# Infer beat amplitudes from robust circular profile matching, then solve with those fixed.
s=s.replace('    scale = np.ones(group.max()+1)','''    # Calibrate each acquisition against the known-flux, transported profile.
    scale = np.ones(group.max()+1)
    best = np.full_like(scale,np.inf)
    direction = (baseline@d.axes.T)[:,None,:]
    for trial in np.linspace(.75,1.25,51):
        e = y-trial*direction
        e -= 2*V[:,:,None]*np.rint(e/(2*V[:,:,None]))
        cost = conf*np.log1p(np.sum(e*e,axis=2)/(.025+3*noise**2))
        score = np.bincount(group.ravel(),cost.ravel())
        scale[score<best] = trial
        best = np.minimum(best,score)''')
s=s.replace('    # Linearize the gated observations around the current physical field.\n    # Eliminate the small block of unknown stroke amplitudes at each step.', '    # Robust phase recovery with fixed calibration.')
s=s[:s.index('        def pool(x):')]+'''        gram.flat[::p+1] += 1.
        coef = solve(gram,rhs,assume_a='pos',check_finite=False)
'''+s[s.index('        field = baseline.copy()'):]
(strong/'reconstruct.py').write_text(s)
