import os
from pathlib import Path
folder=Path(__file__).parent
for source, parts in [('network',['basis']),('diffusion',['atlas','exact'])]:
    path=Path(source+'.py')
    s=path.read_text()
    for name in parts:
        s=s.replace('        raise NotImplementedError',(folder/(os.getenv('BODY','exact') if name=='exact' else name)).read_text().rstrip(),1)
    path.write_text(s)
