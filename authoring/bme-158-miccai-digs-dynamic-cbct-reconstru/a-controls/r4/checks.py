from pathlib import Path
import json
import sys
import statistics
from lock import *
for tag in sys.argv[1:]:
    rows=read(tag)
    if not rows: continue
    print(tag,len(rows))
    print('              mean     max      plain     half     short    lag')
    for k in keys:
        values=[x[k] for x in rows]
        a=[x[k] for x in rows if not(x['half_fan'] or x['short_arc'] or (k=='preview_peak5' and x['high_lag']))]
        header=[statistics.mean(values), max(values),max(a or [0])]
        print(k[:11].ljust(11), *[f'{v:.6f}' for v in header+[max([x[k] for x in rows if x[p]] or [0]) for p in ['half_fan','short_arc','high_lag']]])
