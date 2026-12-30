from pathlib import Path
import hashlib,re
p=Path('tests/run_verifier.py')
s=p.read_text()
for f in ('CONTRACT.md','worker.py','smoke.py','Dockerfile'):
    sha=hashlib.sha256((Path('environment')/f).read_bytes()).hexdigest()
    if '"'+f+'": "' in s:
        s=re.sub('"'+re.escape(f)+'": "[0-9a-f]+"','"'+f+'": "'+sha+'"',s)
    else:
        s=s.replace('FIXED_FILE_SHA256 = {','FIXED_FILE_SHA256 = {\n    "'+f+'": "'+sha+'",')
p.write_text(s)
