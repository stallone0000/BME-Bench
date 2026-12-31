from pathlib import Path
import shutil,secrets
r=Path(__file__).resolve().parent
task=r.parents[2]/'tasks'/r.parent.name
fresh=str(tuple(secrets.randbelow(2**31) for _ in range(2)))
print(fresh)
dst=shutil.copytree(task/'tests',r/'validation-tests')
(r/'validation.seed').write_text(fresh+'\n')
p=dst/'verify.py'
p.write_text(p.read_text().replace('(31947207, 489583751)',fresh))
