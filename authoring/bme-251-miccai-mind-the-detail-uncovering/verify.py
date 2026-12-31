import json, pathlib, sys
sys.path.insert(0,'/tests')
from grade import accepts, np
folder=pathlib.Path('/evidence')
for path in sorted(folder.iterdir()):
    if path.suffix not in ('','.log'): continue
    record=json.loads(path.read_text().splitlines()[0])
    g=np.array(record['groups'])
    assert (g.mean(0)==record['mean']).all()
    result=int(accepts(g.mean(0),g,np.array(record['peak'])))
    assert result==record['reward']
    print(path.name,result)
