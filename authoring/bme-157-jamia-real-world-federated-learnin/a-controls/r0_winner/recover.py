"""Replay only source edits from the winning Harbor agent. Run in this directory."""
import hashlib, json, pathlib, shutil, subprocess, tempfile
root=pathlib.Path.cwd().parents[3]
trial=pathlib.Path(json.loads((pathlib.Path('../../HARBOR-SOL62M-R0.json')).read_text())['attempts'][2]['trial_dir'])
assert (trial/'verifier/reward.txt').read_text().strip()=='1.0'
tr=trial/'agent/trajectory.json'
steps=json.loads(tr.read_bytes())['steps']
with tempfile.TemporaryDirectory() as d:
    d=pathlib.Path(d)
    shutil.copytree(root/'easy-pool'/(pathlib.Path.cwd().parents[1].name+'__round-0')/'environment/fedrad',d/'fedrad')
    edits=[]
    for i in (13,14,15,19,20,26,31,37,41,44,51,53,57):
        raw=steps[i]['tool_calls'][0]['arguments']['input']
        assert raw.count(chr(96))==2 and '${' not in raw
        cmd=raw.split(chr(96))[1].replace(chr(92)*2,chr(92))
        if i!=14:
            cmd=cmd.split('p.write_text(s)\nPY')[:-1]
            cmd='p.write_text(s)\nPY'.join(cmd)+'p.write_text(s)\nPY'
        cmd=cmd.replace('/tmp/fedrad_fingerprint.py','./fedrad_fingerprint.py')
        edits.append(f'# trajectory step {i}\n'+cmd+'\n')
    replay='set -eu\n'+''.join(edits)
    pathlib.Path('edits.sh').write_text(replay)
    subprocess.run(['bash','-ec',replay],cwd=d,check=True)
    out='set -eu\ncd /workspace\n'
    for p in sorted((d/'fedrad').glob('*/*.py')):
        if p.name in ['local_backend.py','__init__.py']:continue
        compile(p.read_bytes(),str(p),'exec')
        out+=f"cat > {p.relative_to(d)} <<'END_R0_FILE'\n"+p.read_text()+"END_R0_FILE\n"
    pathlib.Path('apply.sh').write_text(out)
    print(tr,hashlib.sha256(tr.read_bytes()).hexdigest())
