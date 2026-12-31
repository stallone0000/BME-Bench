from pathlib import Path
import hashlib,json,shutil,subprocess,re,tempfile
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
job=root/'synth/harbor-jobs/bme-sol-bme-254-ieeejbhi-togs-ga-r1-a1-1798705886/bme-254-ieeejbhi-togs-gaussian-s__7HGUqFH'
assert float((job/'verifier/reward.txt').read_text())==1.
traj=job/'agent/trajectory.json'
print('trajectory',hashlib.sha256(traj.read_bytes()).hexdigest())
commands=[]
for s in json.loads(traj.read_text())['steps']:
    if s['step_id'] not in (11,13,21,25,33,39,43,57,59,66,74,79,85,93):continue
    raw=s['tool_calls'][0]['arguments']['input'].split(chr(96))[1]
    assert not re.search(r'(?<!\\)\\[^\\]',raw) and '${' not in raw
    for row in raw.replace('\\\\','\\').splitlines():
        if row.startswith("p=Path('/tmp/"):
            commands.append('PY')
            break
        if row.startswith(('PYTHONPATH','time ','g++ ','python3 smoke','env ','/usr/bin/')):break
        if not row.startswith('cp '):commands.append(row)
script='\n'.join(commands)+'\n'
assert '/tmp/angio' not in script
(a/'r2/replay.sh').write_text(script)
assert hashlib.sha256(script.encode()).hexdigest()=='97d917a8978ff039a9f5c7595a495b2537d2458c8c1f1b12ff80bd14a51c744d'
dest=a/'a-controls/r1_winner'
with tempfile.TemporaryDirectory() as d:
    for folder in ['scene','gaussian_renderer']:
        shutil.copytree(root/'easy-pool'/(a.name+'__round-1')/'environment'/folder,Path(d)/folder)
    subprocess.run(['bash','-e'],input=script,text=True,cwd=d,check=True)
    if not dest.exists():
        shutil.copytree(d,dest)
        shutil.copy2(a/'a-controls/r0_winner/run.sh',dest)
    digests=[]
    for p in sorted(Path(d).rglob('*.*')):
        rel=p.relative_to(d)
        assert p.read_bytes()==(dest/rel).read_bytes()
        digests.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(rel))
    (dest/'SHA256SUMS').write_text('\n'.join(digests)+'\n')
    print(*digests,sep='\n')
