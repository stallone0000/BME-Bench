"""Extract only the five workspace writes, dropping exploratory tests."""
import json, glob, sys, pathlib, subprocess, shutil, hashlib
base=pathlib.Path(__file__).resolve().parents[1]
dst=base/'a-controls'/'r0_winner'
archive=base.parents[1]/'easy-pool'/(base.name+'__round-0')
for name in ('encoder','decoder','model'):
    shutil.copyfile(archive/'environment'/'models'/(name+'.py'),dst/'models'/(name+'.py'))
src=next(pathlib.Path(sys.argv[1]).glob('agent/sessions/**/*.jsonl'))
lines=src.read_text().splitlines()
for idx in (37,54,63,72,124):
    part=json.loads(lines[idx])['payload']['input'].split(chr(96))[1].split('\nPY')[0]
    assert '${' not in part and '\\' not in part.replace('\\\\n','')
    part=part.replace('\\\\n','\\n')+'\nPY\n'
    subprocess.run(['bash','-e'],input=part,cwd=dst,text=True,check=True)
print(src,hashlib.sha256(src.read_bytes()).hexdigest())
for p in sorted((dst/'models').glob('*.py')):
    print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name,p.stat().st_size)
