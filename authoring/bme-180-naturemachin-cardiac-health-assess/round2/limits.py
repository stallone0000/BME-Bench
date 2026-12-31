from summary import data
from pathlib import Path
import sys
results=[data(x)['metrics'] for x in sys.argv[1:]]
root=Path('../../../tasks/bme-180-naturemachin-cardiac-health-assess')
caps={}
for row,vals in results[0].items():
    caps[row]=[]
    for metric in vals:
        samples=[r[row][metric]['value'] for r in results]
        mean=sum(samples)/len(samples)
        limit=round(mean/.805,2)
        if min(samples)/limit<.76 or max(samples)/limit>.85:
            print(row,metric,samples)
        caps[row].append(limit)
table=''.join('| '+name+' | '+' | '.join(f'{x:.2f}' for x in cap)+' |\n' for name,cap in caps.items())
print(table)
p=root/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('| I + V2 |')]+table+s[s.index('\nVerification uses'):])
p=root/'tests/verify.py'
s=p.read_text()
code='CEILINGS = {\n'+''.join('    "' + row + '": '+str(values)+',\n' for row,values in caps.items())+'}'
p.write_text(s[:s.index('CEILINGS =')]+code+s[s.index('\n\nTIME_LIMIT_SEC'):])
