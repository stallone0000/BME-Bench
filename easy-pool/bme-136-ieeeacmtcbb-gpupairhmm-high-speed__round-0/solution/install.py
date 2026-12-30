from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parent
def fill(name, files):
    path = Path(name)
    parts = iter(files)
    def inject(m):
        return m[1] + Path(next(parts)).read_text().rstrip() + '\n' + m[2]
    path.write_text(re.sub(r'(?ms)(^ *// BEGIN EDIT\n).*?(^ *// END EDIT)', inject, path.read_text()))
fill('pairhmm_kernels.cuh', [root/'state.inc',root/'join.inc'])
if len(sys.argv) == 1 or sys.argv[1] != '-':
    fill('tuningconfigs.hpp', [sys.argv[1] if len(sys.argv)>1 else root/'plan.inc'])
