import sys, re, os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
t=Path('../../tasks')/Path.cwd().name
pooled, worst = sys.argv[1:6], sys.argv[6:]
assert len(worst)==5
p=t/'tests/verify.py'
s=p.read_text()
for key,values in [('LIMIT',pooled),('WORST',worst)]:
    s=re.sub('^'+key+' = .*',key+' = np.array(['+', '.join(values)+'])',s,flags=re.M)
p.write_text(s)
p=t/'environment/CONTRACT.md'
lines=p.read_text().rstrip().splitlines()
for i in range(5):
    lines[i-5]=lines[i-5].split('|')[0]+'|'+lines[i-5].split('|')[1]+f'| {pooled[i]} | {worst[i]} |'
p.write_text('\n'.join(lines)+'\n')
