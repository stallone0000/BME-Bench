import os,hashlib,re
from pathlib import Path
t=Path(os.environ["t"])
c=t/'environment/CONTRACT.md'
v=t/'tests/run_verifier.py'
s=c.read_text()
b=Path('repair/original/run_verifier.py').read_text()
old=['0.0665','0.0796','0.064','0.071','0.115','0.133','0.091','0.104','0.026','0.0299','0.02785']
new=['0.0404','0.065','0.0256','0.0395','0.060','0.068','0.072','0.0845','0.01745','0.0245','0.0212']
s=s.split('| Hold error |')[0]+'| Hold error |'+Path('repair/old-contract.md').read_text().split('| Hold error |')[1]
replacements=dict(zip(old,new))
pat=re.compile('|'.join(map(re.escape,old)))
s=pat.sub(lambda m: replacements[m[0]],s)
b=pat.sub(lambda m: replacements[m[0]],b)
c.write_text(s)
b=re.sub(r'"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(c.read_bytes()).hexdigest()+'"',b)
v.write_text(b)
