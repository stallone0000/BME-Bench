"""Extract the six edit commands only, without running the recorded shell."""
import json,sys
from pathlib import Path
src, = Path(sys.argv[1]).glob("agent/sessions/*/*/*/*")
out = Path(__file__).parent
for i,line in enumerate(src.read_text().splitlines()):
    if i in (45,54,61,68,82,98):
        s=json.loads(line)['payload']['input'].split('cmd:`')[1].split('`')[0]
        (out/f'{i}.txt').write_text(s.replace('\\\\','\\'))
import subprocess,shutil
archive=Path(sys.argv[2]).resolve()/'environment'
for name in ['utils.py','run_small_filtering.py']:
    shutil.copyfile(archive/name,out/name)
for i,n in [(45,74),(54,392),(61,109),(68,8),(82,40),(98,43)]:
    path=out/f'{i}.txt'
    subprocess.run(['bash','-eu'],input='\n'.join(path.read_text().splitlines()[:n])+'\n',text=True,cwd=out,check=True)
    path.unlink()
