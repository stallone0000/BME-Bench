import sys,hashlib,re
from pathlib import Path
t=Path('tasks')/Path(__file__).absolute().parent.name
locks={p: hashlib.sha256((t/'environment'/p).read_bytes()).hexdigest() for p in ['models/__init__.py','engine.py','models/operators.py']}
file=t/'tests/verify.py'
file.write_text(re.sub(r'^LOCK = .*','LOCK = '+repr(locks),file.read_text(),flags=re.M))
