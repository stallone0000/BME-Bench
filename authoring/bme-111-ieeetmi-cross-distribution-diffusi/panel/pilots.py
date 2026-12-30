from pathlib import Path
import shutil
for i in range(3):
 p=Path('p'+str(i))
 shutil.copytree('original',p,dirs_exist_ok=True)
 f=p/'recover.py'
 s=f.read_text().replace('(.12,1.,1.)','(.36,1.,1.)').replace('165,205,205,230','165,260,290,295').replace('.016,.007','.012,.004')
 if i==1:
    s=s.replace('range(3):\n            u','range(5):\n            u').replace('offset+change','error+change').replace('out-error+change','out-.45*error+change').replace('.85*spill','1.25*spill')
 if i==2:
    s=s.replace('range(3):\n            u','range(5):\n            u').replace('offset+change','error+change').replace('out-error+change','out-.4*error+change').replace('.85*spill','1.35*spill').replace('3, 0, 1.5','3, 1, 1.5').replace('det.b,0,1.5','det.b,1,1.5')
 f.write_text(s)
