"""Run inside a disposable task container with /tests mounted read-only."""
import json
import os
from contextlib import chdir
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, '/tests')
import grade


def trial(launch, running, expected):
    # First replay advances a nonzero monotonic clock before the second call.
    now = 2000.
    launches = []
    killed = []

    def spawn(args, stdout, **kw):
        nonlocal now
        launches.append(now)
        stdout.write(b'{}')
        stdout.flush()
        if len(launches) == 2:
            now = 2000. + running
        return SimpleNamespace(pid=len(launches), poll=Mock(side_effect=[None, 0]),
                               wait=Mock(), returncode=0)

    def replay(i, plan):
        nonlocal now
        now = 2000. + (launch if i == 0 else 579.)
        return dict(errors=[], ratios=[0.5]*4)

    clock = SimpleNamespace(monotonic=lambda: now, sleep=lambda dt: None)
    with patch.multiple(grade, time=clock, regimes=[('first',), ('last',)],
                        generate=lambda i: i, replay=replay, rss=lambda pid: 0,
                        subprocess=SimpleNamespace(Popen=spawn, DEVNULL=-3),
                        os=SimpleNamespace(killpg=lambda pid, sig: killed.append(pid))):
        grade.main()
    rows = json.loads(Path('results.json').read_text())['cases']
    assert rows[0]['pass'] and rows[1]['errors'] == expected, rows
    assert len(launches) == (1 if expected == ['budget exhausted'] else 2)
    assert killed == list(range(1, len(launches)+1))
    assert float(Path('reward.txt').read_text()) == float(not expected)
    print('launch', launch, 'running poll', running, expected or 'passed after replay at 579')


with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
    trial(574.999, 574.999, [])
    trial(575., None, ['budget exhausted'])
    trial(575.001, None, ['budget exhausted'])
    trial(574., 575., ['timeout'])
    trial(574., 576., ['timeout'])

# Exercise the real shell fallback with a simulated timeout utility.
wrapper = """
timeout() {
    [[ "$*" == "-k 3 585 python3 -IB /tests/grade.py" ]] || exit 99
    echo 1.0 > reward.txt
    echo '{}' > results.json
    if (( elapsed_ms >= 1000 * $3 )); then return 124; fi
    return 0
}
source /tests/test.sh
"""
for ms in [584999, 585000, 585001]:
    subprocess.run(['bash', '-c', wrapper], check=True, env=dict(os.environ, elapsed_ms=str(ms)))
    logs = Path('/logs/verifier')
    assert float((logs/'reward.txt').read_text()) == float(ms < 585000)
    if ms >= 585000:
        assert json.loads((logs/'results.json').read_text())['counts']['fail'] == 1
    print('wrapper', ms, 'ms', (logs/'reward.txt').read_text().strip())
