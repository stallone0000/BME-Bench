from pathlib import Path
import re
t=Path.cwd().parents[1]/'tasks'/Path.cwd().name
mean='0.0247 0.00264 0.00077 0.00101 0.0168 0.540'.split()
peak='0.0288 0.00336 0.00115 0.00137 0.0181 0.548'.split()
p=t/'tests/score.py'
s=p.read_text()
p.write_text(s[:s.index('limits=')]+'limits=np.array([['+', '.join(mean)+'],\n                 ['+', '.join(peak)+']])\n\n'+s[s.index('def assess'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
for key,a,b in zip('Kernel Fields Sensitivity Delivery Target Burden'.split(),mean,peak):
 s,n=re.subn(r'(?m)^(\| '+key+r' \| .*? \| )\S+ \| \S+ \|$',rf'\g<1>{a} | {b} |',s)
 assert n==1
p.write_text(s)
