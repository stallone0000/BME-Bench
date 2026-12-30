from pathlib import Path
import json,subprocess,math
Path('/tmp/truth').write_text('1\n2 2 3\n1 1\n0 1\n1 0\n0 1\n1 0 1 1\n3 1 0 1\n2 1 1 0\n')
perfect=['0 1 0 0','0 0 0 1','0 0 1 0','0 1 0 1','1 0 0 1','0 1 1 0','1 0 0 1']
def score(rows):
 Path('/tmp/pred').write_text('\n'.join(rows)+'\n')
 return json.loads(subprocess.run(['/tmp/grade','score','/tmp/truth','/tmp/pred'],capture_output=True).stdout)
def values(rows):
 d=score(rows)
 assert d['ok']
 return [d[k] for k in ('Location','Path','Minor','Mixed','Transmission','Dosage')]
assert values(perfect)==[0.]*6
alt=perfect.copy()
alt[0]='0 .3 0 .7'
alt[3]='1 0 0 1'
u=-math.log(.3)
assert all(abs(x-y)<1e-10 for x,y in zip(values(alt),[.98/3,u/3,u/2,u/2,.5,4/6]))
for bad in ['nan','inf','-.1','1.1','.97','1 0']:
 assert not score(['0 '+bad+' 0 0']+perfect[1:])['ok']
assert not score(perfect[1:])['ok'] and not score(perfect+perfect[:1])['ok']
print('Six perfect and perturbed metrics, invalid values and missing/extra rows checked.')
