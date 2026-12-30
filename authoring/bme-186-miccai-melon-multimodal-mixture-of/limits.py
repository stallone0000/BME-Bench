from pathlib import Path
import re
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
limits=[
 ('quiet_rms', 0.00134,0.001705),
 ('active_relative',0.123,0.150),
 ('gap_relative',0.55,0.65),
 ('A_mae_scaled',0.0209,0.0277),
 ('D_rms_clipped',1.64,1.99),
 ('P_mae',0.00210,0.00290)
]
p=task/'tests/verify_monitor.py'
s=p.read_text()
q=task/'environment/CONTRACT.md'
lines=q.read_text().splitlines()
i=lines.index('|---|---:|---:|')+1
for j,(k,m,c) in enumerate(limits):
    s,n=re.subn('    "'+k+'": \\([.0-9]+, [.0-9]+\\),',f'    "{k}": ({m}, {c}),',s)
    assert n==1
    lines[i+j]=lines[i+j].split('|',2)[0]+'|'+lines[i+j].split('|',2)[1]+f'| {m} | {c} |'
p.write_text(s.replace('MAX_RSS_MIB = 1536.0','MAX_RSS_MIB = 1280.0'))
q.write_text(('\n'.join(lines)+'\n').replace('1536 MiB','1280 MiB'))
