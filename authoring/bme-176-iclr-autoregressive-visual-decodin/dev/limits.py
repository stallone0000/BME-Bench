from pathlib import Path
import secrets
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
s=(root/'dev/before_limits.py').read_text()
c=(root/'dev/before_limits.md').read_text()
names=['initial_coordinates','final_coordinates','root_brier','event_log_loss','contrast','localized_contrast']
limits={
    'pooled': (.690,.485,.478,.389,.308,.349),
    'standard': (.701,.497,.491,.400,.314,.358),
    'dropout': (.748,.535,.505,.421,.336,.378),
    'restricted': (.695,.476,.480,.381,.298,.329)
}
assert all(limits['pooled'][j] < (4*limits['standard'][j]+limits['dropout'][j]+limits['restricted'][j])/6 for j in range(6))
new='METRICS = '+repr(tuple(names))+'\nLIMITS = {\n'
for label,values in limits.items():
    new+=f'    "{label}": dict(zip(METRICS, {values})),\n'
new+='}\nCEIL_POOLED = LIMITS["pooled"]\n'
s=s[:s.index('CEIL_REGIME =')]+new+s[s.index('MAX_PEAK_RSS_MIB ='):]
s=s.replace('        early = release(rec, fam, "deadline4_valid", infer_fn, next(samples))','''        data = next(samples)
        if data["live"].sum(axis=1).min() <= 8:
            limits = LIMITS["dropout"]
        elif np.any(data["transition"] == 0):
            limits = LIMITS["restricted"]
        else:
            limits = LIMITS["standard"]
        early = release(rec, fam, "deadline4_valid", infer_fn, data)
        del data''')
s=s.replace('CEIL_REGIME','limits')
s=s.replace('        print(fam, metrics, flush=True)\n','')
s=s.replace('            snapshot = {k:', '            snapshot = {k:')
s=s.replace('            yield snapshot','            if r == 5:\n                del p6, eeg\n            yield snapshot')
a=c.index('|Error|')
b=c.index('The pooled value')
rows=c[a:b].strip().splitlines()[2:]
c=c[:a]+'''|Error|Definition within a regime|Pooled maximum|Standard|Dropout|Restricted|
|---|---|---:|---:|---:|---:|
'''+''.join('|'.join(row.split('|')[:3])+'|'+''.join(f'{values[i]:.3f}|' for values in limits.values())+'\n' for i,row in enumerate(rows))+'''
Every regime must meet all six ceilings in its applicable column. Use **Dropout** if any run has at most eight live leads. Otherwise use **Restricted** if any entry of the target `transition` array equals zero. Use **Standard** in all other cases. The pooled ceilings apply in addition to the regime ceilings.

'''+c[b:]
(task/'environment/CONTRACT.md').write_text(c)
(task/'tests/verify.py').write_text(s)
