"""Materialise the blind replicate suite with only RNG stream offsets changed."""
from pathlib import Path
import shutil, secrets, json
root = Path(__file__).resolve().parent
task = root.parents[2]/'tasks'/root.parent.name
dst = root/'validation'
shutil.copytree(task/'tests', dst, dirs_exist_ok=True)
seedfile = root/'validation_seeds.json'
if not seedfile.exists():
    seedfile.write_text(json.dumps({str(x):secrets.randbelow(90000000)+10000000 for x in (81271,91831,391811)}, indent=2))
for path in dst.glob('*.py'):
    src = path.read_text()
    for old,new in json.loads(seedfile.read_text()).items():
        src=src.replace(old+'+',str(new)+'+')
    path.write_text(src)
