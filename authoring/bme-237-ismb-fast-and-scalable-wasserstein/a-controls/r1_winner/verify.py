from pathlib import Path
import json,hashlib,subprocess,tempfile
a=Path(__file__).resolve().parents[2]
logs=a/'logs-r2'
original=next((a.parents[1]/'synth/harbor-jobs/bme-sol-bme-237-ismb-fast-and-sc-r1-a1-1798644001').glob('*Eo6Mgak/verifier/results.json'))
module=Path(__file__).parent/'panel/ot.py'
assert hashlib.sha256(module.read_bytes()).hexdigest()=='5001384265aadca408703f8922d7312c81ce684b15df880cbb74a955689d9569'
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp)/'panel').mkdir()
    subprocess.run(['bash','-e',logs/'initial-edits.sh'],cwd=tmp,check=True)
    start=(Path(tmp)/'panel/ot.py').read_bytes().splitlines(keepends=True)[:149]
    end=(logs/'view.txt').read_bytes().splitlines(keepends=True)[9:]
    assert b''.join(start+end)==module.read_bytes()
text=(logs/'archive.log').read_text()
r=json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
o=json.loads(original.read_text())
assert r['reward']==o['reward']==1 and r['summary_metrics']==o['summary_metrics']
print('Verified frozen module and',sum(map(len,r['summary_metrics'].values())),'exact metric matches')
