from pathlib import Path
import shutil
p=Path("p15")
shutil.copytree('p14',p,dirs_exist_ok=True)
f=p/'recover.py'
s=f.read_text().replace('.38 if power == .125 else .12','.36').replace('165,205,205,230','165,230,245,260').replace('185,260,350,550','185,260,330,420').replace('65,70,80,95','55,65,80,95').replace('if not follow and h > .18:', 'if not follow and h > .19:').replace('3, 0, .65','3, 0, .6').replace('det.b,0,.65','det.b,0,.6')
f.write_text(s)
