import re
from pathlib import Path
for name,parts in [('pairhmm_kernels.cuh',['state','join']),('tuningconfigs.hpp',['competent'])]:
    p=Path(name)
    it=iter(parts)
    def insert(m):
        return m[1]+Path('/controls/'+next(it)+'.inc').read_text()+m[2]
    p.write_text(re.sub(r'(?ms)(^ *// BEGIN EDIT\n).*?(^ *// END EDIT)',insert,p.read_text()))
