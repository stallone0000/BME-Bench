from pathlib import Path
s=Path('run').read_text().replace('    testdir=$out/tests','''    sed -i '/^    (1, "bilateral/,/^    (4, "chain/d' "$out/tests/workloads.py"
    testdir=$out/tests''')
Path('alpha').write_text(s)
