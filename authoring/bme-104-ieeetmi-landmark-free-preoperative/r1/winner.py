"""Check recovery from the archived edits and all 57 native benchmark records."""
import json,subprocess,tempfile,shutil,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
winner=here.parent/'a-controls/r0_winner/models'
archived=Path('easy-pool')/(here.parent.name+'__round-0')
native=next(Path('synth/harbor-jobs').glob('bme-sol-bme-104-ieeetmi-landmark-r0-a1-1798576315/*Zmtt6yy/verifier'))
with tempfile.TemporaryDirectory() as tmp:
    dst=Path(tmp)/'models'
    dst.mkdir()
    for name in ('matching.py','deform.py'):
        shutil.copyfile(archived/'environment/models'/name,dst/name)
    subprocess.run(['bash',here/'replay-edits.sh'],cwd=tmp,check=True)
    for p in sorted(dst.iterdir()):
        assert p.read_bytes()==(winner/p.name).read_bytes()
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)
old=json.loads((native/'results.json').read_text())
recovered=json.loads((here/'recovered.json').read_text())
assert old['counts']==recovered['counts']=={'total':57,'pass':57,'fail':0}
assert old['cases']==recovered['cases'] and old['families']==recovered['families']
print('Archived reward', (native/'reward.txt').read_text().strip())
print('Recovered solver matched all 57 case records exactly, including all float64 metrics.')
