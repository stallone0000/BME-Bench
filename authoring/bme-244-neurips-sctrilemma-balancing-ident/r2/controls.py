from pathlib import Path
folder = Path(__file__).resolve().parents[1]
path = folder/'a-controls'
def body(file):
    return file.read_text().split("<<'PY'\n")[1].split('\nPY\n')[0]+'\n'
s = body(folder.parents[1]/'tasks'/folder.name/'solution/solve.sh')
(path/'standalone_bypass.py').write_text(s.split('        # Improve count fidelity')[0]+'        return p, np.zeros((n,4,24))\n')
# Joint count, activity, local calibration and decoder fit. Infer continuous
# split odds and source yields for each individual block from neutral start.
local = body(folder/'r2'/'local.sh').replace('Joint negative-binomial fit to overlapping lysate pools.', 'Local pressure and yield fit to overlapping lysate pools.')
(path/'strong_competent_baseline.py').write_text(local)
# Equal-aliquot simultaneous fit without split calibration.
static = local.replace('Local pressure and yield fit to overlapping lysate pools.', 'Joint triplet model with equal aliquot sizes.')
static = static.replace('return expit(mass-mass[nxt]+valve[block])','return np.full_like(mass,.5)').replace('diff = (p-p[nxt])*l*(1-l)*scale','diff = np.zeros_like(p)')
static = '\n'.join(x for x in static.split('\n') if not x.strip().startswith(('mass[:]','valve[:]')))
(path/'decoupled_or_static.py').write_text(static)
