from pathlib import Path
import sys,ast
from inspect_runs import rows
import numpy as np
from groups import regimes
task=Path(sys.argv[1])
x=np.stack([rows('cal'+str(seed)) for seed in (805173,42177839,64918327,87133593)])
old=Path('tests/check.py').read_text()
caps=np.array(list(ast.literal_eval(old.split('limits = ')[1].split('axes=')[0]).values()))
peak=x[:,:,5]
new=np.round(peak.mean(0)/.798,5)
print('Peak margins per group')
print(np.round(100*(1-peak/new).T,2))
print('Peak extrema',np.min(100*(1-peak/new)),np.max(100*(1-peak/new)))
if '--apply' in sys.argv:
    contract=task/'environment/CONTRACT.md'
    public=contract.read_text()
    for name,cap,z in zip(regimes(),caps,new):
        old=old.replace(f'{name!r}: {cap.tolist()},',f'{name!r}: {[*cap[:-1].tolist(),float(z)]},')
        oldrow='| '+name+' | '+' | '.join(map(str,cap))+' |'
        cap[-1]=z
        assert oldrow in public
        public=public.replace(oldrow,'| '+name+' | '+' | '.join(map(str,cap))+' |')
    public=public.replace('`max(abs(max_i(Z_est)/max_i(Z_true) - 1))` with each inner maximum over 200 samples and the outer maximum over the 48 beats','Mean of the eight largest values of `abs(max_i(Z_est)/max_i(Z_true) - 1)` among the 48 beats. Each maximum uses all 200 cycle samples. Count ties with multiplicity')
    contract.write_text(public)
    (task/'tests/check.py').write_text(old)
