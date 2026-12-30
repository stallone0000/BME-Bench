from pathlib import Path
import hashlib
p=Path('tests/grade.py')
s=p.read_text().split('LOCK = ')[0]
lock=[]
for f,start in [('geometry_functions.py',''),('pipeline.py',''),('ecg_functions.py','    def predict('),('electrophysiology_functions.py','    def fit(')]:
 b=(Path('environment')/f).read_bytes()
 n=b.index(start.encode()) if start else 0
 lock.append((f,n,hashlib.sha256(b[:n] if n else b).hexdigest(),hashlib.sha256(b).hexdigest()))
s+='LOCK = '+repr(lock)+'\n\nif __name__=="__main__":\n    sys.exit(0 if run(int(sys.argv[1]) if len(sys.argv)>1 else SEED) else 1)\n'
p.write_text(s)
