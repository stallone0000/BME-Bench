from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import panel

for name in sys.argv[1:]:
    with np.load(name, allow_pickle=False) as data:
        raw = SimpleNamespace(**data)
    result = panel.run(raw)
    with open('out/'+name+'.bin','wb') as f:
        for a in result:
            a.astype('<f8').tofile(f)
