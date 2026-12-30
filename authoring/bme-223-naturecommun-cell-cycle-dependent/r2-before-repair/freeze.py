from pathlib import Path
import json,re,hashlib
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
data=json.load(open(root/'runs/duplex/results.json'))
names=['Pooled','Inversions','Translocation relay','Homolog cancellation','Circles','Multiple chromosomes','Mixed']
values=[c['detail']['loss'] for c in data['cases'] if 'loss' in c['detail']]
assert len(values)==35
values=values[-5:]+values[:-5]
limits=[[f'{v/(.813 if i==0 else .805):.7f}' for v in values[5*i:5*i+5]] for i in range(7)]
p=t/'environment/CONTRACT.md'
s=p.read_text()
for name,ls in zip(names,limits):
 s=re.sub(r'^\| '+name+' .*$', '| '+name+' | '+' | '.join(ls)+' |',s,flags=re.M)
p.write_text(s)
p=t/'tests/grader.cpp'
s=p.read_text()
s=s[:s.index('    {',s.index('static const double CEIL'))]+'\n'.join('    {'+', '.join(row)+'},' for row in limits)+s[s.index('\n};',s.index('static const double CEIL')):]
s=s.replace('L3=2738M','L3=2555M (snap to 405M)').replace('Near-max intervals (N ~ 140) and max windows','Seven chromosomes and max windows').replace('Bridge 1: int 6 [9M+1, 20M] (wait: centromere is [9M, 10M] so must start at <=9M! use 9M!)','Bridge 1 traverses int 6 from 20M to 9M.')
s=s.replace('if (!endp || *endp != \'\\0\' || !isfinite(v))','if (endp != tok.c_str()+tok.size() || !isfinite(v))')
s=s.replace('err_msg = "non-finite or malformed token \'" + tok + "\' at line " + to_string(line_no);','err_msg = "non-finite or malformed token at line " + to_string(line_no);')
s=s.replace('        for(int pass=0;pass<=int(duplex);pass++) {\n','        for(int pass=0;pass<=int(duplex);pass++) {\n')
i=s.index('        if(pass) ids=')
j=s.index('\n        }',s.index('g.pools.push_back(pool);',i))
s=s[:i]+'\n'.join('    '+l for l in s[i:j].splitlines())+s[j:]
p.write_text(s)
p=t/'tests/test.sh'
s=re.sub('POOLED_CEILINGS = .*','POOLED_CEILINGS = ['+', '.join(limits[0])+']',p.read_text())
s=s.replace('round(losses[k], 6)','losses[k]').replace('round(pooled_val, 6)','pooled_val')
s=s.replace('    proc = subprocess.run(\n        ["g++"', '    proc = subprocess.run(\n        ["g++"')
i=s.index('    proc = subprocess.run(')
j=s.index('    dt = ',i)
s=s[:i]+'    try:\n'+''.join('    '+l for l in s[i:j].splitlines(True))+'''    except subprocess.TimeoutExpired:
        proc = subprocess.CompletedProcess([], 124, "", "build timeout")
'''+s[j:]
p.write_text(s)
