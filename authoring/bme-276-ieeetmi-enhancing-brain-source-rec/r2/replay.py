"""Check command provenance and reconstruct only the two submitted files."""
import json,sys,pathlib,subprocess,shutil,tempfile
r=pathlib.Path(__file__).resolve().parent
a=r.parent
root=a.parents[1]
trial=root/'synth/harbor-jobs/bme-sol-bme-276-ieeetmi-enhancin-r1-a1-1798710814/bme-276-ieeetmi-enhancing-brain__k6LAoDb'
rollout=next((trial/'agent/sessions').rglob('*.jsonl'))
archive=root/'easy-pool'/(a.name+'__round-1')/'environment'
with tempfile.TemporaryDirectory() as temp:
    for file in ('EEG_forward_model.py','unet.py'):
        shutil.copy(archive/file,temp)
    for event in map(json.loads,rollout.open()):
        ix=event['ordinal']
        if ix in [46,60,112,163,197,208]:
            cmd=event['payload']['item']['command'][-1]
            assert cmd+'\n'==(r/f'{ix}.sh').read_text()
            edit='\n'.join(line for line in cmd.splitlines() if not line.startswith(('python3 smoke.py','PYTHONPATH=', 'sed -i ', 'ls -la')))
            subprocess.run(['bash','-e'],input=edit,text=True,cwd=temp,check=True)
    for file in ('EEG_forward_model.py','unet.py'):
        assert (pathlib.Path(temp)/file).read_bytes()==(a/'a-controls/r1_winner'/file).read_bytes()
        print(file,'replay exact')
def first(p):
    return json.loads(p.read_text())['summary']['sessions']['ref_head0']
assert first(r/'positive/results.json')==first(trial/'verifier/results.json')
print(first(r/'positive/results.json'))
