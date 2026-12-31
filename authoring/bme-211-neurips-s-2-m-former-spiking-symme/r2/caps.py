"""Freeze loss limits only from development and calibration runs."""
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
m1,m2=[json.loads((here/f'dev/{key}.json').read_text())['metrics'] for key in ['clock','clock2']]
cap={}
for reg in ['pooled',*[r for r in m1 if r!='pooled']]:
    cap[reg]={}
    for metric,x in m1[reg].items():
        y=m2[reg][metric]
        value=round((x+y)*.5/(.814 if reg=='pooled' else .802),4)
        if reg=='blink_and_mains_surge' and metric=='F': value=.0330
        # Incorporate the third calibration panel. Slow motion had the
        # widest between-panel spread in tap errors.
        overrides={'slow_reference_motion':{'E':.0321,'U':.084,'F':.0410,'M':.0836},
                   'low_gain':{'M':.0703},
                   'broadband_pickup':{'M':.0701},
                   'intermittent_link':{'U':.0891,'F':.0401}}
        cap[reg][metric]=overrides.get(reg,{}).get(metric,value)
    print(reg,cap[reg])
    for m in [m1,m2]:
        print(*(round(100*(1-m[reg][k]/v),2) for k,v in cap[reg].items()))
for k,v in cap['pooled'].items():
    assert v<sum(m[k] for r,m in cap.items() if r!='pooled')/6
if 'apply' in sys.argv:
    p=t/'tests/workloads.py'
    s=p.read_text()
    labels={'pooled':'Pooled'}
    exec(s[s.index('REGIME_LABELS ='):s.index('CEILINGS =')],globals())
    labels.update(REGIME_LABELS)
    i=s.index('CEILINGS =')
    j=s.index('def _ar2',i)
    text='CEILINGS = {\n'
    for r,row in cap.items():
        text+=f'    "{r}": dict('+', '.join(f'{k}={v}' for k,v in row.items())+'),\n'
    p.write_text(s[:i]+text+'}\n\n\n'+s[j:])
    p=t/'environment/CONTRACT.md'
    s=p.read_text()
    i=s.index('| Pooled |')
    j=s.index('All 42 comparisons',i)
    text=''.join('| '+labels[r]+' | '+' | '.join(map(str,row.values()))+' |\n' for r,row in cap.items())
    p.write_text(s[:i]+text+'\n'+s[j:])
