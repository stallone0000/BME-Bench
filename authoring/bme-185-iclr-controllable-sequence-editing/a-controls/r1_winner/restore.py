"""Run from the benchmark root. Replay just the source heredocs in launch order."""
from pathlib import Path
import json, re, shutil, subprocess, tempfile

root=Path(__file__).resolve().parent
job=Path('synth/harbor-jobs/bme-sol-bme-185-iclr-controllabl-r1-a1-1798615097/bme-185-iclr-controllable-sequen__ubCjSDA')
session=next(job.glob('agent/sessions/**/*.jsonl'))
commands=[p['command'][2] for l in session.read_text().splitlines()
          if (p:=json.loads(l)['payload'].get('item',{})).get('type')=='CommandExecution']
assert len(commands)==27
with tempfile.TemporaryDirectory() as tmp:
    shutil.copyfile('easy-pool/bme-185-iclr-controllable-sequence-editing__round-1/environment/model.py',Path(tmp)/'model.py')
    # CommandExecution items are logged at completion. The three longest
    # in-flight checks finished after the subsequent edits.
    for i in (4,5,8,10,12,11,18,14,16,23):
        source=commands[i].replace('/tmp/modecode.txt','modecode.txt').replace('/tmp/commitcode.txt','commitcode.txt')
        segments=re.findall(r"^(?:python3 -|cat >>? (?:lab_reconstruction.py|modecode.txt|commitcode.txt)) <<'PY'\n.*?^PY$",source,re.S|re.M)
        assert len(segments)==(2 if i in (4,10,12) else 1)
        for segment in segments:
            subprocess.run(['bash','-ec',segment],cwd=tmp,check=True)
        if i==16:
            size=Path(tmp,'lab_reconstruction.py').stat().st_size
            stat=next(p["aggregated_output"] for l in session.read_text().splitlines() if (p:=json.loads(l)["payload"].get("item",{})).get("type")=="CommandExecution" and p["command"][2]==commands[19])
            assert f"lab_reconstruction.py {size}" in stat,stat[-100:]
            print('pre-comment helper size',size)
    for f in ('model.py','lab_reconstruction.py'):
        shutil.copyfile(Path(tmp)/f,root/f)
