from pathlib import Path
import re
for f in ['tuningconfigs.hpp','pairhmm_kernels.cuh']:
    src=(Path(__file__).parent/f).read_bytes()
    pat=rb'(?ms)(^ *// BEGIN EDIT\n)(.*?)(^ *// END EDIT\n)'
    blocks=iter(re.findall(pat,src))
    p=Path(f)
    p.write_bytes(re.sub(pat,lambda m:m[1]+next(blocks)[1]+m[3],p.read_bytes()))
    assert re.findall(pat,p.read_bytes())==re.findall(pat,src)
