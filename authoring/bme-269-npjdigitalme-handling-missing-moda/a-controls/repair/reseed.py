"""Create an exact private replica with independent center RNG bases."""

import secrets, shutil, sys, re
from pathlib import Path

source, target = map(Path, sys.argv[1:])
shutil.copytree(source, target)
p = target / "generator.py"
s = p.read_text()


def random_base(m):
    return m[1] + str(10**12 + secrets.randbelow(10**12))


s, n = re.subn(
    r'("(?:Referral|Normalization|Contamination|Attrition)": )\d{5,}', random_base, s
)
assert n == 4
p.write_text(s)
