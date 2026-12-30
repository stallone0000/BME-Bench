from pathlib import Path
import hashlib, json, shlex
root=Path('a-controls/r1_winner')
src,digest=(root/'source.txt').read_text().splitlines()
src=Path(src)
assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
items=[9,12,14,26,32,43,52,55,58,63]
cmds=[]
for line in src.read_text().splitlines():
    if not line.startswith('{'):continue
    d=json.loads(line)
    i=d.get('item',{})
    if d['type']=='item.completed' and 'command' in i:
        num=int(i['id'][5:])
        if num in items:
            assert shlex.split(i['command'])[2]+'\n'==(root/f'command_{num}.sh').read_text()
            cmds.append(num)
assert cmds==items
print('PASS trajectory digest and ten verbatim edit commands',cmds)
def read(path):return json.loads(Path(path).read_text())
def plans(data):
    return {x['name']:x['details'] for x in data['cases'] if 'motion' in x['details']}
out=Path('results/r2')
trial=read(src.parents[1]/'verifier/results.json')
archive=read(out/'archive.json')
assert trial['reward']==archive['reward']==1.
a=plans(archive)
assert len(a)==12
for k,v in plans(trial).items():
    for m in ['target','motion','distal','interim','heat','max_target','max_entrance','max_distal','min_d95','min_v95']:
        assert a[k][m]==v[m], (k,m)
print('PASS archive reward 1.0 and exact agreement on 12 x 10 endpoints')
h=(out/'archive.log').read_text().splitlines()[:3]
assert h==(out/'r1_winner.log').read_text().splitlines()[:3]
for line in h:
    digest,name=line.split()
    assert hashlib.sha256((root/"engine"/name).read_bytes()).hexdigest()==digest
print('PASS identical installed method files',*h,sep='\n')
current=read(out/'r1_winner.json')
assert current['reward']==0.
assert len(plans(current))==12
for k,d in plans(current).items():
    assert not d['charge_ok'] and not d['regime_limits_ok']
    print(k,'terminal balances',d['charge_terminal'],'target',d['target'],'interim',d['interim'])
print('PASS reward 0.0 on hardened task, 12 valid replays, all 12 fail even without the charge interlock')
