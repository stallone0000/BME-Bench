import hashlib,json,sys,shlex,subprocess,pathlib,shutil
base=pathlib.Path(__file__).resolve().parents[1]
dst=base/'a-controls'/'r1_winner'
archive=base.parents[1]/'easy-pool'/(base.name+'__round-1')
for f in ('encoder','model','decoder'):
    shutil.copyfile(archive/'environment/models'/(f+'.py'),dst/'models'/(f+'.py'))
log=pathlib.Path(sys.argv[1])/'agent/codex.txt'
cmds={}
for line in log.read_text().splitlines():
    if line.startswith('{"type":"item.completed"'):
        e=json.loads(line)['item']
        if e['id'] in ('item_9','item_12','item_14','item_20','item_23'):
            assert e['exit_code']==0 or e['id'] in ['item_20','item_23']
            cmd=shlex.split(e['command'])[2]
            if e['id']=='item_14': cmd=cmd.split('\nPY\n')[0]+'\nPY'
            if e['id'] in ('item_20','item_23'): cmd=cmd.splitlines()[0]
            cmds[e['id']]=cmd
assert len(cmds)==5
print(log,hashlib.sha256(log.read_bytes()).hexdigest())
for i,cmd in cmds.items():
    print(i,hashlib.sha256(cmd.encode()).hexdigest())
    subprocess.run(['bash','-e'],input=cmd+'\n',cwd=dst,text=True,check=True)
rollout=next(pathlib.Path(sys.argv[1]).glob('agent/sessions/**/*.jsonl'))
lines=rollout.read_text().splitlines()
print(rollout,hashlib.sha256(rollout.read_bytes()).hexdigest())
file=dst/'models/calibration.py'
for n in (129,162,231):
    patch=json.loads(lines[n])['payload']['input'].split(chr(96))[1]
    print('patch',n,hashlib.sha256(patch.encode()).hexdigest())
    assert patch.startswith('*** Begin Patch\n*** Update File: models/calibration.py\n') and '\\' not in patch
    data=file.read_text()
    offset=0
    for h in patch.split('*** End Patch')[0].split('@@\n')[1:]:
        before=''.join(line[1:]+'\n' for line in h.splitlines() if line[0]!='+')
        after=''.join(line[1:]+'\n' for line in h.splitlines() if line[0]!='-')
        at=data.index(before,offset)
        data=data[:at]+after+data[at+len(before):]
        offset=at+len(after)
    file.write_text(data)
for p in sorted((dst/'models').glob('*.py')):
    print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name,p.stat().st_size)
