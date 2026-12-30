#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
t=$(realpath "../../../tasks/$id")
mkdir -p invalid/timeout/log
cp "$t"/environment/{graph,trajectory}.py invalid/timeout/
sed -i '/# BEGIN EDIT/a\        import time\n        time.sleep(900)' invalid/timeout/graph.py
docker run --rm -i --network none --cpus 2 --memory 4g \
  -v "$t/tests:/tests:ro" -v "$PWD/invalid/timeout:/workspace:ro" \
  -v "$PWD/invalid/timeout/log:/logs/verifier" "bmebench-b-$id:verify" python3 - <<'PY'
import json, signal, subprocess, time
from pathlib import Path
# Exercise the actual signal path once the restore worker is alive.
p = subprocess.Popen(['/tests/test.sh'])
for _ in range(1200):
    for cmd in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if b'/tests/worker.py\0restore\0' in cmd.read_bytes():
                worker = cmd.parent
                judge = int((worker/'status').read_text().split('PPid:')[1].split()[0])
                temp = (worker/'cwd').resolve().parent
                signal_pid = int(Path(f'/proc/{judge}/status').read_text().split('PPid:')[1].split()[0])
                args = Path(f'/proc/{signal_pid}/cmdline').read_bytes().split(b'\0')
                assert args[:6] == [b'timeout',b'-s',b'INT',b'-k',b'3',b'600'], args
                import os
                os.kill(signal_pid, signal.SIGINT)
                assert p.wait(timeout=15) == 0
                assert not worker.exists() and not temp.exists()
                out = Path('/logs/verifier')
                assert (out/'reward.txt').read_text().strip() == '0.0'
                assert json.loads((out/'results.json').read_text())['counts']['fail'] == 1
                print('PASS 600s timeout configured, injected interrupt reaped worker, cleaned temp and preserved zero reward')
                raise SystemExit(0)
        except FileNotFoundError:
            continue
    time.sleep(.05)
raise RuntimeError('restore worker missing')
PY
