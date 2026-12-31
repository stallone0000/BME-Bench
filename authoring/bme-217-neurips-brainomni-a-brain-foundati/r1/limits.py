import re,sys
from pathlib import Path
keys=['rms_z','rms_h','mae_p','mae_f','mae_event']
pooled=[.068,.0575,.183,.106,.060]
regime=[.088,.074,.190,.113,.068]
p=Path(sys.argv[1])/'tests/grade.py'
s=p.read_text()
for name,limits in zip(('POOLED','REGIME'),(pooled,regime)):
 s=re.sub('THRESH_'+name+r' = \{[^}]+\}', 'THRESH_'+name+' = {\n'+''.join('    "'+k+'": '+str(v)+',\n' for k,v in zip(keys,limits))+'}',s)
p.write_text(s)
