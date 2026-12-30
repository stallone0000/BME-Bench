from pathlib import Path
import re
p=Path('tests/verify.py')
x=['0.00408','0.00412','0.00865','0.00860','0.000860']
y=['0.00545','0.00575','0.01230','0.01195','0.001130']
s=p.read_text()
for name,z in [('pooled',x),('worst',y)]:
    s=re.sub('^'+name+'=.*',name+'=np.array(['+','.join(z)+'])',s,flags=re.M)
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().splitlines()
for i in range(5):
    s[i-5]=s[i-5].split('|')[0]+'|'+s[i-5].split('|')[1]+'| '+x[i]+' | '+y[i]+' |'
p.write_text('\n'.join(s)+'\n')
