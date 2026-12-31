"""Replicate the current verifier, resampling both suite and isolation probes."""
from pathlib import Path
import secrets
import sys

root = Path(__file__).resolve().parent
task = root.parents[1] / 'tasks' / root.name
name = sys.argv[1]
assert name in ('independent', 'pilot', 'fresh', 'stress', 'validation', 'unseen', 'holdback', 'blind', 'confirmation')
dest = root / 'repair' / name
dest.mkdir(exist_ok=True)
seed = dest / 'seed'
if not seed.exists():
    seed.write_text(f'{secrets.randbits(60)} {secrets.randbits(60)}\n')
main, probe = seed.read_text().split()
for p in (task / 'tests').iterdir():
    source = p.read_text()
    if p.name == 'phantom.py':
        for old, new in [('741900', main), ('918273', probe)]:
            assert source.count('base_seed=' + old) == 1
            source = source.replace('base_seed=' + old, 'base_seed=' + new)
    (dest / p.name).write_text(source)
if name in ('stress', 'validation', 'unseen', 'holdback', 'blind', 'confirmation'):
    template = (dest.parent/'match_template').read_text()
    targets = (dest.parent/'strata.json').read_text().strip()
    with (dest/'phantom.py').open('a') as file:
        file.write(template.replace('SEED', main).replace('TARGETS', targets))
    (dest/'strata.py').write_text((dest.parent/'strata.py').read_text())
