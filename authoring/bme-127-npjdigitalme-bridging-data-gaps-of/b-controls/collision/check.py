"""Run inside the private control container, never in the shipped grader."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile
import os

variant = sys.argv[1]
if variant == 'helper':
    Path('bank.py').write_text('import numpy as np\n\ndef source_ids(domain):\n    return np.unique(domain)\n')
    sampler = Path('dataset/replay.py')
    sampler.write_text('from bank import source_ids\n' +
                       sampler.read_text().replace('np.unique(domain)', 'source_ids(domain)'))

hashes = []
def observe(frame, event, result):
    if event == 'return' and frame.f_code.co_name == 'reference':
        assert frame.f_code.co_filename == '/tests/bank.py'
        hashes.append([hashlib.sha256(v.tobytes()).hexdigest() for v in result])

with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    # Replicate the original script directory for the pre-repair snapshot only.
    if variant == 'original':
        sys.path.insert(0, '/tests')
    sys.setprofile(observe)
    try:
        runpy.run_path('/tests/grade.py')
    finally:
        sys.setprofile(None)
    report = json.loads(Path('results.json').read_text())
    assert [c['id'] for c in report['cases'] if 'errors' in c] == list(range(12))
    assert len(hashes) == 12 and all(len(row) == 4 for row in hashes)
    if variant == 'helper':
        assert sys.modules['bank'].__file__ == '/workspace/bank.py'
    report['reference_sha256'] = hashes
    print(json.dumps(report, indent=2))
