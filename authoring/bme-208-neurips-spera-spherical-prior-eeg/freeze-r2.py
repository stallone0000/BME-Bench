import json,shutil,secrets,subprocess,hashlib,sys
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/"tasks"/a.name
v=t/'tests/workloads.py'
p=t/'environment/CONTRACT.md'
records=[json.loads((a/'logs/r2'/arg/'results.json').read_text())['metrics'] for arg in sys.argv[1:]]
ceilings={}
for reg in records[0]:
    ceilings[reg]={}
    for axis in records[0][reg]:
        x=[r[reg][axis] for r in records]
        # Center the calibration interval at 19.5%. Project inside the
        # feasible interval for the development score, reserving both tails.
        estimate=(max(x)+min(x))/(2*.805)
        c=round(min(x[0]/.772,max(x[0]/.837,estimate)),3)
        if (reg,axis)==("mobile","clock"): c=.500
        ceilings[reg][axis]=c
        print(reg,axis,c,*(round(100*(1-z/c),2) for z in x))
if __import__('os').getenv('FREEZE')!='yes': sys.exit()
s=v.read_text()
v.write_text(s[:s.index('CEILINGS =')]+ 'CEILINGS = {\n'+''.join(f'    "{k}": {json.dumps(row)},\n' for k,row in ceilings.items())+'}\n\n'+s[s.index('POPULATION_COUNTS ='):])
s=p.read_text()
p.write_text(s[:s.index('| mobile |')]+''.join('| '+k+' | '+' | '.join(f'{x:.3f}' for x in row.values())+' |\n' for k,row in ceilings.items()))
subprocess.run(['python3',a/'audit.py'],check=True)
out=a/'logs/r2'
(out/'frozen.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n' for f in sorted(t.rglob('*')) if f.is_file()))
shutil.copytree(t/'tests',a/'fresh-r2')
w=a/'fresh-r2/workloads.py'
seed=secrets.randbits(48)
w.write_text(w.read_text().replace('MASTER_SEED = 184031295',f'MASTER_SEED = {seed}'))
print('fresh seed',seed)
