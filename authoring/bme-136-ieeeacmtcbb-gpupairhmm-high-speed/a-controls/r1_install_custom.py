from pathlib import Path
import re, sys

def fill(name, files):
    path = Path(name)
    parts = iter(files)
    def inject(m):
        return m[1] + Path(next(parts)).read_text().rstrip() + '\n' + m[2]
    path.write_text(re.sub(r'(?ms)(^ *// BEGIN EDIT\n).*?(^ *// END EDIT)', inject, path.read_text()))

fill('pairhmm_kernels.cuh', [sys.argv[1], sys.argv[2]])
fill('tuningconfigs.hpp', [sys.argv[3]])
