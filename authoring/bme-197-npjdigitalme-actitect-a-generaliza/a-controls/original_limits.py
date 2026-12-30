"""Reproduce the original independent grader inside the disposable test copy."""
import hashlib
from pathlib import Path
import re

p = Path('/tests/verify_suite.py')
text = p.read_text()
for name, limits in [('POOLED_LIMITS', (4.93, 10.25, 6.80, .80, 3.16)),
                     ('REGIME_LIMITS', (5.50, 11.75, 7.85, .96, 4.06))]:
    a = text.index(name + ' = {')
    b = text.index('}', a)
    values = iter(limits)
    text = text[:a] + re.sub(r'\d+\.\d+,', lambda m: f'{next(values):.2f},', text[a:b]) + text[b:]
assert hashlib.sha256(text.encode()).hexdigest() == '0226e8b6029906401a66eb30a9a3dc29bfc23e7124e66ad3aa059118e3a7199b'
p.write_text(text)
