"""Rebuild both winning files from the archived session's editing calls."""
import json, tempfile, subprocess, shutil, sys, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
author=here.parents[1]
trial=Path(json.loads((author/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
archive=author.parents[1]/'easy-pool'/(author.name+'__round-1')/'environment'
session,=(trial/'agent'/'sessions').rglob('*.jsonl')
assert float((trial/'verifier/reward.txt').read_text())==1
assert hashlib.sha256(session.read_bytes()).hexdigest()=="71bff47368b5406ab04b39ddc83dfc9631f0860ff79ffb7f6b260e6f6ccc74c4"
calls=[json.loads(line)['payload'] for line in session.read_text().splitlines()]
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/'models').mkdir()
    for path in ('inverse.py','models/var_eeg.py'):
        shutil.copyfile(archive/path,root/path)
    # Retain source edits only. Remove probes and benchmarking calls.
    for i in (54,65,73,95,163,225,262,310,351,377,385,412,438,469,527,543,558):
        call=calls[i]['input']
        src=call.split('`')[1].replace('\\\\','\\')
        if 'tools.apply_patch' in call:
            path=root/src.splitlines()[1].split()[-1]
            s=path.read_text()
            at=0
            for h in src.split('*** End Patch')[0].split('\n@@\n')[1:]:
                old,new=[''.join(l[1:] for l in (h.rstrip("\n")+"\n").splitlines(True) if l[0] in (' ',sign)) for sign in '-+']
                pos=s.index(old,at)
                s=s[:pos]+new+s[pos+len(old):]
                at=pos+len(new)
            path.write_text(s)
        else:
            src=src.rsplit('\nPY\n',1)[0] if i in (351,385) else src.split('\nPY\n',1)[0]
            src=src.replace('/tmp/',tmp+'/').replace('/workspace/',tmp+'/')+'\nPY\n'
            subprocess.run(['bash','-ec',src],cwd=root,check=True)
    for path in ('inverse.py','models/var_eeg.py'):
        out=here/Path(path).name
        if sys.argv[1:]==['--extract']:
            shutil.copyfile(root/path,out)
        compile(out.read_text(),path,"exec")
        assert out.read_bytes()==(root/path).read_bytes()
        print(path,hashlib.sha256(out.read_bytes()).hexdigest())
