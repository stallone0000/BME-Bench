import json,sys
sets = [json.load(open('recheck/'+arg+'.json'))['summary']['sla'] for arg in sys.argv[1:]]
for axis in sets[0]:
    for mode in ('pooled','worst'):
        vals = [d[axis][mode] for d in sets]
        print(f"{axis:21} {mode:6}", *[f"{v:.7f}" for v in vals],
            'target band',round(max(vals)/.82,7),round(min(vals)/.76,7),
            'outer', round(max(vals)/.85,7), round(min(vals)/.72,7))
