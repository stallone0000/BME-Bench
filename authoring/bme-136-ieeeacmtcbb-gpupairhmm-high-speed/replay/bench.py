import sys,subprocess,random
from pathlib import Path
root=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name/'tests'
exec((root/'grade.py').read_text().split('try:grade()')[0].replace('/tests',str(root)))
data=[generate(k,j) for k in range(12) for j in range(5)]
for reads,h in data:
    assert max(map(len,h))<=512 and len(h)<=160
    for r in reads:assert len(set(map(len,r.split())))==1
s=''.join(f'{len(r)} {len(h)}\n'+'\n'.join(r+h)+'\n' for r,h in data)
for prog in sys.argv[1:]:
    cuts=subprocess.check_output(['./'+prog],input=s,text=True).splitlines()
    rows=[metrics(r,h,list(map(int,c.split()))) for (r,h),c in zip(data,cuts)]
    for k,n in enumerate(names):budget(n,rows[k*5:k*5+5])
    budget('pooled',rows,True)
    print(prog)
    for name,v in families.items(): print(name,*[round(x,6) for x in v.values()])
