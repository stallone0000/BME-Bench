from pathlib import Path
import subprocess
from glob import glob
base=Path.cwd()
t=base.parents[1]/'tasks'/base.name
p=t/'solution/adapter.inc'
s=(base/'repair/freeze.inc').read_text()
s=s.replace('    # Propagate the outer boundary with the predicted bulk motion, then\n    # look for a local interface of either polarity. No fixed wall area.\n    # Reference wall displacement has a free global mode. Use the\n    # observed motion of both contours to initialize that mode.', '''    # Convert lumen motion to a first-order outer displacement, then
    # estimate its common offset from recent motion and proposals.''').replace('    i,p,other,q =','    i,p,other,_ =').replace('    # Estimate the common change in wall thickness from both surfaces.\n','')
s=s.replace('# Differences of displacement couple the two surfaces locally. Constant\n# expansion or contraction of either surface is in the spatial nullspace.', '''# The spatial penalty acts on angular variation in relative displacement.
# Its zero-frequency mode is free. A separate temporal term follows the
# estimated change in that mode from one acquisition to the next.''')
s=s.replace('def fit_profile(image, ref, initial, prior, drift):','def fit_profile(image, ref, initial, prior, drift):')
start=s.index('    # Estimate local receive')
end=s.index('    ratio = (initial')
part=s[start:end].replace('    reg = (target@ridge)[:,:,None]', '    return target, ridge')
s=s[:start]+'''    target, ridge = tissue_priors(image,initial)
    reg = (target@ridge)[:,:,None]
    # The first two surface derivatives are localized Gaussian kernels.
    # A free exterior slope absorbs slower changes outside the transition.
    exterior = np.maximum(rad-initial[1,:,None]-2,0)/3
'''+s[end:]
s=s.replace('dx/10, np.maximum(rad-initial[1,:,None]-2,0)/3','dx/10, exterior')
s=s.replace('def fit_profile', 'def tissue_priors(image,initial):\n'+part+'\n\ndef fit_profile')
s=s.replace('        # The slope\'s derivative is constant and absorbed by the intercept.','''        # Freeze the local gain field during the geometric step. Eliminate
        # the linear coefficients with the Schur complement of their Gram block.''')
s=s.replace('    j = np.clip(at,0,46.999)\n    k = j.astype(int)','    j = np.clip(at,0,47)\n    k = np.minimum(j.astype(int),46)')
p.write_text(s)
ruff=sorted(glob('/data/shared/cache/uv/archive-v0/*/bin/ruff'))[0]
for f in (p,t/'solution/bank.inc',base/'a-controls/strong_competent_baseline/adapter.inc'):
    f.write_bytes(subprocess.check_output([ruff,'format','--isolated','--no-cache','--stdin-filename','solution.py','-'],input=f.read_bytes()))
