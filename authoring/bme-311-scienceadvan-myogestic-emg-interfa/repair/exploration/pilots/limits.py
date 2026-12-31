import os,hashlib,re
from pathlib import Path
t=Path(os.environ["t"])
c=t/'environment/CONTRACT.md'
v=t/'tests/run_verifier.py'
s=c.read_text()
b=Path('repair/frozen.py').read_text()
old=['0.0665','0.0796','0.064','0.071','0.115','0.133','0.091','0.104','0.026','0.0299','0.02785']
new=['0.0415','0.070','0.0257','0.036','0.0615','0.070','0.0755','0.092','0.0186','0.026','0.0224']
s=s.split('| Hold error |')[0]+'| Hold error |'+Path('repair/old-contract.md').read_text().split('| Hold error |')[1]
replacements=dict(zip(old,new))
pat=re.compile('|'.join(map(re.escape,old)))
s=pat.sub(lambda m: replacements[m[0]],s)
b=pat.sub(lambda m: replacements[m[0]],b)
c.write_text(s)
b=re.sub(r'"CONTRACT.md": "[0-9a-f]+"','"CONTRACT.md": "'+hashlib.sha256(c.read_bytes()).hexdigest()+'"',b)
v.write_text(b)
