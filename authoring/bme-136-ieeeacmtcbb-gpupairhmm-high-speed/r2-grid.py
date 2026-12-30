import sys,subprocess,statistics
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'tests'))
import gen_workloads as gen
tmp=a/'r2-calibration'
subprocess.run([a/"r2-probe"],check=True,stdout=subprocess.DEVNULL)
res=[]
for seed in range(7):
 gen.BASE_SEED=705832+seed*123456
 gen.generate_all(tmp/'ensemble')
 out=subprocess.check_output([tmp/'plan.inc.exe'],stdin=open(tmp/'ensemble/suite12.in')).decode()
 for row in out.splitlines(): res.append(list(map(float,row.split()[1:])))
for i in range(13):
 def fmt(x):return ' '.join(f"{a:.5f}" for a in x)
 vals=list(zip(*(res[i::12] if i<12 else res)))
 print(i+1,fmt(map(min,vals)),fmt(map(max,vals)))
