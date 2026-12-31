"""One set of public and executable ceilings. Order follows the contract."""
from pathlib import Path
import ast, json, sys
t=Path('../../../../tasks') / Path('../..').resolve().name
src=Path("pilot/run_verifier.py").read_text()
exposures=[int(m.split(',')[0]) for m in Path('ortho.py').read_text().split('            nt=')[1:]]
assert len(exposures)==12
src=src.replace('half_fan, short_arc, high_lag)', 'half_fan, short_arc, high_lag, nt)')
src=src.replace('        return SHORT_ARC_LIMITS[metric]', '''
        # Mean inter-exposure interval relative to a 48-view scan.
        if metric == "tracking_mm":
            return SHORT_ARC_LIMITS[metric] * 47 / (nt - 1)
        return SHORT_ARC_LIMITS[metric]''')
src=src.replace('                case_rec["metrics"]["high_lag"] = high_lag', '''                nt = len(npz["timestamps"])
                case_rec["metrics"]["nt"] = nt
                case_rec["metrics"]["high_lag"] = high_lag''')
keys=list(ast.literal_eval(next(n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0],"id","")=="LIMITS_MEAN")))
def tables(sets):
    return dict(zip(['LIMITS_MEAN','LIMITS_SCAN','HALF_FAN_LIMITS','SHORT_ARC_LIMITS','HIGH_LAG_LIMITS'],[
        dict(zip([keys[i] for i in indices],values,strict=True))
        for indices,values in zip((range(6),range(6),range(6),(3,5,4),(4,)),sets,strict=True)
    ]))
def limit(tables,k,m):
    if m.get('high_lag') and k in tables['HIGH_LAG_LIMITS']:
        return tables['HIGH_LAG_LIMITS'][k]
    if m['short_arc'] and k in tables['SHORT_ARC_LIMITS']:
        base=tables['SHORT_ARC_LIMITS'][k]
        return base*47/(m.get('nt',48)-1) if k=='tracking_mm' else base
    if m['half_fan'] and k in tables['HALF_FAN_LIMITS']:
        return tables['HALF_FAN_LIMITS'][k]
    return tables['LIMITS_SCAN'][k]
def read(tag):
    p=Path('results')/tag/'console.log'
    return [json.loads(line)['metrics'] for line in p.read_text().splitlines() if line.startswith('{"id":')]
def summary(tag,cap=None):
    scans=read(tag)
    for m,n in zip(scans,exposures):
        m.setdefault("nt",n)
    def val(k,m):
        return m[k]/limit(cap,k,m) if cap else m[k]
    print(tag,len(scans))
    for k in keys:
        avg=sum(m[k] for m in scans)/len(scans)
        peak=max(val(k,m) for m in scans)
        if cap:
            print(f"{k:24} {100*(1-avg/cap['LIMITS_MEAN'][k]):.2f}% {100*(1-peak):.2f}%")
        else:
            print(f"{k:24} {avg:.6f} {peak:.6f}", *(f"{max([m[k] for m in scans if f(m)]+[0]):.6f}" for f in (lambda m:not(m['short_arc'] or m['half_fan']),lambda m:m['half_fan'],lambda m:m['short_arc'])))
def install(cap):
    a,b,c,d,e=cap.values()
    body = '\n\n'.join(k+' = '+json.dumps(v,indent=4) for k,v in cap.items())
    (t/'tests/run_verifier.py').write_text(src[:src.index("LIMITS_MEAN =")] + body + src[src.index('\n\n\ndef scan_limit'):])
    p=t/'environment/CONTRACT.md' 
    text=p.read_text()
    cite='\n'.join(f'| `{k}` | {a[k]} | {b[k]} |' for k in keys)
    extra=f"""
Use the individual limits below for the specified protocols. The pooled limits always apply to all twelve scans together. The half-fan condition uses nominal offsets and the short-arc condition uses unwrapped angles. Apply the half-fan limits first, then short-arc limits, then high-lag limits. Each override changes only the listed metric. All unlisted limits stay as above.

| Protocol | Metric | Maximum on each scan |
|---|---|---:|
"""
    for name,cs in (("Half-fan",c),("Short arc",d),("High lag",e)):
        extra+=''.join(f'| {name} | `{k}` | {v} |\n' for k,v in cs.items())
    extra+="""
Half-fan means `max(abs(offDetector[0])) > 0.20 * nDetector[0] * dDetector[0]`. Short arc means `angles[-1] - angles[0] <= 1.5 * pi` radians. High lag means the sum of the two stored `mix` weights in float64 is at least 0.25. Higher lag reduces the contribution of the current exposure and amplifies noise in live estimates. The geometry limits account for truncation, angular coverage and the fraction of a scan covered by the five-exposure window.

"""
    extra=extra.replace(f"| Short arc | `tracking_mm` | {d['tracking_mm']} |", f"| Short arc | `tracking_mm` | {d['tracking_mm']} × 47 / (N_t − 1) |")
    extra+="The short-arc tracking limit scales with the mean time between exposures relative to a 48-view scan. Use the actual number of training timestamps, including both endpoints. Do not round the result.\n\n"
    p.write_text(text[:text.index('| `vol_rmse_e3`')]+cite+'\n'+extra+text[text.index('For each metric, pooled margin'):])
if __name__=='__main__':
    cap=tables(json.load(open('limits.json'))) if Path('limits.json').exists() else None
    for arg in sys.argv[1:]:
        if arg=='install': install(cap)
        else: summary(arg,cap)
