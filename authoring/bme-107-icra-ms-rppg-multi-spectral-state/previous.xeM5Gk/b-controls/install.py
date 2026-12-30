from pathlib import Path
import sys,shutil
variant=sys.argv[1]
if variant=='nop':
    sys.exit()
if variant=='standalone-bypass':
    Path('loader.py').write_text('import numpy as np\ndef restore(sample):\n    return np.tile(np.sin(np.arange(160)[:,None]/4),(1,4))\n')
    compile(Path('loader.py').read_text(),'loader.py','exec')
elif variant=='static':
    path=Path('loader.py')
    path.write_text(path.read_text().replace('return np.zeros((160, 4), dtype=np.float64)', '''v=sample["video"]
    z=np.where(v>0,-1000*np.log(np.maximum(v,1e-9)/sample["flat"])/sample["sensitivity"],np.nan)
    return np.clip(np.nan_to_num(np.stack([np.nanmedian(z[:,sample["zone"]==i,1],axis=1) for i in range(4)],axis=1)),-3.,3.)'''))
elif variant=='strong':
    shutil.copy('/controls/classical.py','.')
    for name,old,new in [('loader','np.zeros((160, 4), dtype=np.float64)','recover(sample)'),('reader','np.full(120, 75., dtype=np.float64)','track(pulse)')]:
        f=Path(name+'.py')
        f.write_text(f.read_text().replace('return '+old,'import classical; return classical.'+new))
else:
    raise ValueError(variant)
