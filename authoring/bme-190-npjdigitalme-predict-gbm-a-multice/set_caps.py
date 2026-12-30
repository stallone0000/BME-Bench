import ast,sys,os,re
from pathlib import Path
t=Path(os.environ['t'])
caps=ast.literal_eval(Path('r1/caps.txt').read_text())
p=t/'tests/b_grader.py'
s=p.read_text()
s=s[:s.index('CAPS =')]+ 'CAPS = {\n'+''.join('    "' + k + '": ' + repr(tuple(v)) + ',\n' for k,v in caps.items())+'}\n'+s[s.index('POOLED_LIMITS ='):]
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('All twenty ceilings apply.')]+'''All twenty ceilings apply.

| Scope | Displacement (mm) | Target displacement (mm) | Log volume change | Recurrence transport |
|---|---:|---:|---:|---:|
'''+''.join('| '+k.title()+' | '+' | '.join(map(str,v))+' |\n' for k,v in caps.items())+'\n'+s[s.index('Use the baseline brain mask'):]
p.write_text(s)
