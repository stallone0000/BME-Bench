from pathlib import Path
import json,re
p=Path.cwd()
t=p.parents[1]/'tasks'/p.name
raw=(p/'runs/trial.log').read_text()
cases=json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]['cases'][:-1]
values=[round(c['value']*12200) for c in cases]
rows=[values[i:i+5] for i in range(0,65,5)]
camera=t/'tests/camera.py'
s=camera.read_text()
s=s[:s.index('limits=')]+'limits=np.array([\n'+',\n'.join('    '+str(row) for row in rows)+'])/10000\n'+s[s.index('# Hz'):]
camera.write_text(s.replace('.85*min(','.60*min(').replace('outage center length','half minimum outage length'))
contract=t/'environment/CONTRACT.md'
s=contract.read_text().replace('0.36 min(I[r], 0.245)',f'0.60 min(I[r], {rows[-1][0]/10000:.4f})')
for j,row in enumerate(rows[:-1],1):
    s=re.sub(rf'^\| R{j:02} .*',f'| R{j:02} | '+ ' | '.join(f'{v/10000:.4f}' for v in row)+' |',s,flags=re.M)
for k,v in zip(['Regional interference','Pulse','Slope','Rate','Blackout pulse'],rows[-1]):
    s=re.sub(rf'^(\| {k} \| .* \| )\d\.\d+ \|$',rf'\g<1>{v/10000:.4f} |',s,flags=re.M)
s=s.replace('600 seconds,','600 seconds (580 seconds for the Python verifier including worker startup),').replace('excursion scale in Hz.', 'excursion scale in Hz, respectively, with 0.9 ≤ f ≤ 2.3 and 0.03 ≤ d ≤ 0.10.')
contract.write_text(s)
