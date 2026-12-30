import hashlib,json,re,sys
from pathlib import Path
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
for f in ('decoder.py','evaluation_hook.py'):
    for c in ('preferred','line'):
        assert (a/'a-controls'/c/f).read_bytes()==(a/'b-controls/independent'/c/'code'/f).read_bytes()
for path in Path.cwd().glob('locked-*/grade.py'):
    assert path.read_bytes()==(t/'tests/grade.py').read_bytes()
for line in (a/'PUBLIC-HANDOFF.md').read_text().splitlines():
    if re.match('[a-f0-9]{64} ',line):
        digest,path=line.split()
        assert hashlib.sha256((t/path).read_bytes()).hexdigest()==digest
contract=(t/'environment/CONTRACT.md').read_text().split('| Loss |')[1]
limits=[[float(s.strip()) for s in line.split('|')[2:4]] for line in contract.splitlines()[2:8]]
for key in sys.argv[1:]:
    d=json.loads(Path('logs/locked-'+key+'1/results.json').read_text())
    if not d['families']:print(key,'pending');continue
    for i in range(6):
        assert limits[i]==[d['cases'][-8+i]['limit'],d['cases'][i]['limit']]
    for a in [d['cases'][-8:],d['cases'][:-8]]:
        print(key,[round(100*(1-max(x['value']/x['limit'] for x in a if x['metric']==metric)),3) for metric in d['families']['pooled']])
