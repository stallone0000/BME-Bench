"""Regression tests for realized prevalence, including the ambiguous pair."""
from itertools import combinations
import numpy as np
import fields

def validate(n, lost_one, lost_two, compatible, expected):
    bits = np.zeros((n + n//2, 21))
    bits[:n, :4] = 1
    bits[:lost_one, 3] = 0
    bits[lost_one:lost_one+lost_two, 2:4] = 0
    bits[n:n+compatible, :3] = 1
    bits[n+compatible:, 5] = 1
    try:
        fields.check_envelope(bits, bits[n-1:n], n, 100, .06, .5)
    except ValueError:
        assert not expected
    else:
        assert expected

validate(410, 10, 0, 150, False)
validate(550, 150, 0, 10, True)
validate(1000, 200, 50, 21, True)
validate(1000, 200, 50, 22, False)
validate(1000, 100, 50, 12, True)
validate(1000, 100, 50, 13, False)
validate(1000, 99, 0, 0, False)
validate(1000, 301, 0, 0, False)
validate(1000, 200, 51, 0, False)
print('Prevalence regression passed')
original = fields.check_envelope
def audit(bits, codes, n, *params):
    original(bits, codes, n, *params)
    count = bits[:n].sum(1)
    subsets = {tuple(row) for code in codes for row in
               combinations(np.flatnonzero(code), 3)}
    compatible = sum(tuple(np.flatnonzero(row)) in subsets for row in bits[n:])
    print(n, len(bits)-n, sum(count==3), sum(count<=2), compatible)
print('N debris single_loss multiple_loss compatible')
fields.check_envelope = audit
for i in range(len(fields.CASES)):
    fields.field(i)
