"""Certify that a nonnegative accuracy ceiling is already lost before the last frame."""
from rescore import read,metrics,limits,regimes
import math
for name in ('r1_winner','strong_competent_baseline','instantaneous'):
    data=read(name)['scores']
    print(name,len(data),'completed')
    for i,key in enumerate(metrics):
        lower=math.fsum(frame[i] for frame in data)/126
        first=next((j for j in range(1,len(data)+1) if math.fsum(frame[i] for frame in data[:j])/126>limits[i][0]),None)
        print(key,'pooled lower bound',round(lower,8),'limit',limits[i][0],'first irreversible breach after frame',first)
    assert math.fsum(frame[1] for frame in data)/126>limits[1][0]
    for j,regime in enumerate(regimes):
        seq=data[21*j:21*(j+1)]
        if seq:print(regime,len(seq),'material lower bound',round(math.fsum(row[1] for row in seq)/21,8))
    if name=='r1_winner':
        # Any unobserved terms are nonnegative. The full denominators give
        # conservative lower bounds even if every future estimate is perfect.
        for axis in range(6):
            assert math.fsum(row[axis] for row in data)/126>limits[axis][0]
        for axis in (1,2):
            assert math.fsum(row[axis] for row in data[:4])/126>limits[axis][0]
        print('Certified all six pooled violations on committed data alone.')
