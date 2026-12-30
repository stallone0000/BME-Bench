"""Exercise the frozen grader with actual workers and a virtual suite clock."""
import json, subprocess, sys, time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, '/tests')
import scans

class Clock:
    now = 0
    workers = 0
    samples = []

class Worker(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        Clock.workers += 1

    def poll(self):
        status = super().poll()
        if Clock.workers == 19:
            if status is None:
                if len(Clock.samples) < 3:
                    Clock.now = [575, 576, 584][len(Clock.samples)]
                    Clock.samples.append(Clock.now)
            else:
                Clock.now = 585
        return status

with patch.object(time, 'monotonic', lambda: Clock.now), patch.object(subprocess, 'Popen', Worker):
    import check

result = json.loads(Path('/logs/verifier/results.json').read_text())
reward = Path('/logs/verifier/reward.txt').read_text().strip()
print('workers', Clock.workers, 'last worker active at', Clock.samples,
      'finished', result['seconds'], result['counts'], 'reward', reward, flush=True)
assert Clock.workers == 19 and Clock.samples == [575, 576, 584]
assert result['seconds'] == 585 and result['counts']['pass'] == 20 and reward == '1.0'
