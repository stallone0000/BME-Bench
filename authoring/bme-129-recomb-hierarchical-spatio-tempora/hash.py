import hashlib
from pathlib import Path
import sys
result={}
for name,cut in [('rotary',None),('patch_embed','def windows('),('acquisition',None),('models','    def reconstruct(')]:
    s=Path('environment/'+name+'.py').read_text()
    if cut: s=s.split(cut)[0]
    result[name]=(cut,hashlib.sha256(s.encode()).hexdigest())
Path('tests/pins.py').write_text('PINS = '+repr(result)+'\n')
