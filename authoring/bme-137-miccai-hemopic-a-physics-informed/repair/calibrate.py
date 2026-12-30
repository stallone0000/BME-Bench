from compare import values
from pathlib import Path
import math
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
dev=[(x+y)/2 for x,y in zip(values('cal-dev'),values('cal-extra'))]
limits=[math.ceil(max(y/.819,min(y/.761,x/.79))*1e6)/1e6 for x,y in zip(dev,values('cal-dev'))]
def write(limits):
    contract=t/'environment/CONTRACT.md'
    head=contract.read_text().split('| Pool |')[0]
    rows=[[f'{x:.6f}' for x in limits[i:i+6]] for i in range(0,78,6)]
    (t/'tests/limits').write_text(''.join(' '.join(row)+'\n' for row in rows))
    contract.write_text(head+''.join('| '+str(i or 'Pool')+' | '+' | '.join(row)+' |\n' for i,row in enumerate(rows)))
if __name__=='__main__':write(limits)
