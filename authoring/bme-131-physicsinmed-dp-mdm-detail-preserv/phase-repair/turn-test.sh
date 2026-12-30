#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run --rm -i --cpus 2 --memory 3g --network none -v "$PWD/tasks/$id/solution:/solution:ro" bmebench-a-$id:dev bash -ec 'bash /solution/solve.sh; python3 -' <<'PY'
from sampling import Chemical
import numpy as np
times = np.array([0,.75,1.5,2])/220
train = dict(times=times, shot=np.zeros((4,16,16)))
t = times[:,None,None]
n = 0
for f in [-150,-110,-55,0,55,110,150]:
    for fat in [0,.1,.5,.9,1.]:
        for rate in [0,120]:
            model = Chemical(train)
            start = np.linspace(-4,4,256).reshape(16,16)
            data = (1-fat+fat*np.exp(-440j*np.pi*t))*np.exp(1j*start+(2j*np.pi*f-rate)*t)
            end = start + 2*np.pi*f*times[-1]
            for turns in [-2,-1,0,1,2]:
                model.phase = np.stack((start,end+2*np.pi*turns))
                model.resolve_turn(data)
                # Pure water and pure fat separated by 220 Hz can be identical.
                span = model.phase[1]-end
                if fat == 0 and f+220 <= 150 or fat == 1 and f-220 >= -150:
                    alias = (1-2*fat)*4*np.pi
                    assert min(abs(span).max(),abs(span-alias).max()) < 1e-12
                else:
                    np.testing.assert_allclose(model.phase[1],end,atol=1e-12)
                n += 1
print(n, 'branch tests passed')
PY
