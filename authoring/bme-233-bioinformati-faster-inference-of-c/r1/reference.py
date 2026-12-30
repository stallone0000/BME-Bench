from fixtures import cases
from grade import solve_magnus6_from_aux
from sfs import lift_cm_aux
from collections import OrderedDict
from threadpoolctl import threadpool_limits
import io, numpy as np, sys

data = dict(names=[], regimes=[])
with threadpool_limits(1):
    for i, (name, ns, r, e, pr) in enumerate(cases(int(sys.argv[1]))):
        data["names"].append(name + str(i % 3 + 1))
        data["regimes"].append(name)
        aux = lift_cm_aux(
            OrderedDict(zip("AB", np.add(ns, 1).tolist())), [("A", "B"), ("B", "A")]
        )
        t, f = solve_magnus6_from_aux(aux, e, max_h=5, min_steps=48)
        for key, v in dict(ns=ns, rank=r, epochs=e, probes=pr, T=t, F=f).items():
            data[f"h{i:02d}_" + key] = v
out = io.BytesIO()
np.savez_compressed(out, **data)
sys.stdout.buffer.write(out.getvalue())
