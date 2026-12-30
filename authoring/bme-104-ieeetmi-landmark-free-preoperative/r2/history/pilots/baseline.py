from pathlib import Path
import shutil
a=Path(__file__).resolve().parents[1]
out=a/'a-controls/strong_competent_baseline'
sol=Path('tasks')/a.name/'solution'
for name in ('match_impl','deform_impl'):
    shutil.copyfile(sol/name,out/name)
# Robust model with a noise floor for unresolved motion in the registration likelihood.
s=(sol/'fit.py').read_text()
s=s[:s.index('    if it>=12:')]+s[s.index('    return H+np.diag'):]
s=s[:s.index("    phase = 6*frame['material']")]+"""    B = B[:,:,:active]
"""+s[s.index('    nb,s ='):]
s=s.replace('    prior[7+active:] = 1. if it>=10 else 100.\n','').replace('        c[active:] = np.clip(c[active:],-.06,.06)\n','')
s=s.replace('max(.006,.5','max(.048,.5').replace('max(.055,0.5','max(.16,0.5').replace('**2)*1.2','**2)*4.5')
(out/'fit.py').write_text(s)
