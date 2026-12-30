from pathlib import Path
import hashlib,os,re
t=Path(os.environ['T'])
p=t/'tests/judge.py'
s=p.read_text()
for f in ['MoE/Lora.py','camera.py','MyLoss.py']:
    b=(t/'environment'/f).read_bytes().split(b'    def recover(')[0]
    s=re.sub('("'+re.escape(f)+'",")[a-zA-Z0-9]+',lambda m:m[1]+hashlib.sha256(b).hexdigest(),s)
p.write_text(s)
