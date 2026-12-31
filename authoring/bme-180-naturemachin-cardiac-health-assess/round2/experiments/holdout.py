from pathlib import Path
from shutil import copytree
import secrets,re
copytree('frozen/tests','holdout')
p=Path('holdout/generator.py')
seeds=(secrets.randbits(32),secrets.randbits(32))
p.write_text(re.sub('BASE_SEEDS = .*',f'BASE_SEEDS = {seeds}',p.read_text()))
print(seeds)
