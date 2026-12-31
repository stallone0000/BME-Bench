from pathlib import Path
import secrets
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
dest=root/'holdout'
dest.mkdir(exist_ok=True)
if not (dest/'seed').exists():
    (dest/'seed').write_text(str((secrets.randbits(63), secrets.randbits(63))))
for p in (task/'tests').iterdir():
    if p.is_file():
        (dest/p.name).write_text(p.read_text().replace('(734341, 3843537113028994732)', (dest/'seed').read_text().strip()))
