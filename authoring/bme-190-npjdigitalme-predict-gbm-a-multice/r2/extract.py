from pathlib import Path
import json,subprocess,os
a=Path(__file__).resolve().parents[1]
trial=a.parents[1]/"synth/harbor-jobs/bme-sol-bme-190-npjdigitalme-pre-r1-a1-1798620061/bme-190-npjdigitalme-predict-gbm__eGvDdQn"
os.chdir(a/'a-controls/r1_winner')
for s in json.loads((trial/'agent/trajectory.json').read_text())['steps']:
 i=s['step_id']
 if i not in (12,13,23,29,36,37,43,54,64,82,85):continue
 c=s['tool_calls'][0]['arguments']['input'].split('cmd:`')[1].split('`')[0].replace('\\\\','\\')
 if i in (23,54):
    body=next(l for l in c.splitlines() if l.startswith('sed -i'))
 else:
    body=c[c.index('cat >' if i<=13 else 'python3 - <<'):].split('\nPY\n')[0]+'\nPY'
 subprocess.run(['bash','-ec',body],check=True)
