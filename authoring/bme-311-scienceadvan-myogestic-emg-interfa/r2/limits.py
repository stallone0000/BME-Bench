"""Synchronize just the published ceilings and their digest with the blind verifier."""
from pathlib import Path
from hashlib import sha256
import os, re
root = Path(os.environ['t'])
contract = root / 'environment/CONTRACT.md'
tests = root / 'tests/run_verifier.py'
text = contract.read_text()
rows = [line.split('|')[-3:-1] for line in text.splitlines() if line.startswith('| ')][1:]
assert len(rows) == 5
nums = [v.strip() for col in zip(*rows) for v in col]
nums.append(re.search('also be at most\\s+([0-9.]+)\\. Count', text)[1])
assert all(0 < float(x) < 0.1 for x in nums)
s = Path('frozen/run_verifier.py').read_text()
start = s.index('POOLED_LIMITS:')
end = s.index('REGIME_HOLD_MOTION_MIN_COUNT')
it = iter(nums)
block,n = re.subn(r'0\.\d+',lambda _:next(it),s[start:end])
assert n==11
s = (s[:start]+block+s[end:]).replace(sha256(Path('frozen-contract.md').read_bytes()).hexdigest(),sha256(contract.read_bytes()).hexdigest())
tmp = tests.with_suffix('.tmp')
tmp.write_text(s)
tmp.replace(tests)
