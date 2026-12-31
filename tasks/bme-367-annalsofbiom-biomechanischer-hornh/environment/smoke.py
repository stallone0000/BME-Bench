"""One shape-only check. Run from the module root."""
import json
from pathlib import Path
import subprocess
import tempfile

cfg = dict(Eye=dict(kMeanD=43.5,cylD=.5,cylAxisDeg=90,q=-.2,cctUm=545,
                    periphUm=110,epiUm=50,limbusMm=11.7,iopMmHg=15,ageY=35,stiffness=1),
           Numerics=dict(rings=9,meridians=20,boundary="fixed"))
b = dict(Config=cfg,Pressure=[5,12,22,35,18],
         Force=[[min(i,40)*j for i in range(1,193)] for j in (4,5,8,10)],
         Samples=[dict(X=0,Y=0,Depth=[[float(min(i,40))*.5 for i in range(1,193)]]*4)])
with tempfile.TemporaryDirectory() as d:
    exe = Path(d)/'probe'
    subprocess.run(['go','build','-o',exe,'.'],check=True)
    ans = json.loads(subprocess.check_output([exe],input=json.dumps(b).encode()))
if ans is None:
    print("Built. Identify still returns nil.")
else:
    assert len(ans)==1 and set(ans[0])=={'T','Local','Membrane','Fast','Slow','EHZ','CIT'}
    assert len(ans[0]['T'])==5
    print("Output shape OK. No accuracy check.")
