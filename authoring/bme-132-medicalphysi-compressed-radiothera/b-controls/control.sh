set -eu
cd /workspace
case $1 in
nop) ;;
nan|malformed|crash)
sed -i '/# Extension point/q' engine/factors.py
echo 'def calibrate(c,S,H,W,res):' >>engine/factors.py
case $1 in
nan) echo '    return S.data,H,W*np.nan' ;;
malformed) echo '    return S.data[:-1],H,W' ;;
crash) echo '    import os; os._exit(9)' ;;
esac >>engine/factors.py ;;
standalone-bypass)
echo 'import numpy as np
class Optimization:
    def __init__(self,c): self.case=c
    def plan(self,S,H,W):
        return np.ones(S.shape[1])*.1' >engine/optimization.py
python3 -m py_compile engine/optimization.py ;;
static)
sed -i '/# Extension point/q' engine/optimization.py
echo '    def plan(self,S,H,W):
        d = (S.toarray()+H@W)[self.case["region"]==0]
        return np.full(S.shape[1],self.case["rx"]/self.case["fractions"]/d.sum(1).mean())' >>engine/optimization.py ;;
strong|refit)
cp /ctrl/strong.py /ctrl/refit.py .
sed -i '/# Extension point/q' engine/optimization.py
sed -i '/# Extension point/q' engine/factors.py
echo 'def calibrate(*args):
    from strong import fit
    return fit(*args)' >>engine/factors.py
echo '    def plan(self,S,H,W):
        from strong import solve
        return solve(self.case,S.toarray()+H@W)' >>engine/optimization.py
if [ "$1" = refit ]; then sed -i "s/from strong import fit/from refit import refit as fit/" engine/factors.py; fi ;;
oracle) bash /sol/solve.sh ;;
esac
cp -r /hidden /tests
bash /tests/test.sh
cat /logs/verifier/reward.txt
cat /logs/verifier/results.json
