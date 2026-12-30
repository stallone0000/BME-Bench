cp /impl/classical.py /workspace/
python3 - <<'PY'
from pathlib import Path
for file,call in [('pulse','estimate(self,traces,gain,lag)'),('spatial','measure(self,rgb,reference,response,lag)')]:
    path=Path(file+'.py')
    a,b=path.read_text().split('        # BEGIN SUBMISSION\n')
    path.write_text(a+'        # BEGIN SUBMISSION\n        import classical\n        return classical.'+call+'\n        # END SUBMISSION\n'+b.split('        # END SUBMISSION\n')[1])
PY
