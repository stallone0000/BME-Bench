from pathlib import Path
import shutil
a=Path(__file__).resolve().parent
src=a.parents[1]/'tasks'/a.name/'solution'
ctrl=a/'a-controls'
for name in ['nop','two_step','strong_competent_baseline','decoupled_or_static','standalone_bypass','pooled','endpoint_reserve']:
    d=ctrl/name
    d.mkdir(exist_ok=True)
    if name=='nop':
        shutil.copy2(a/'r1-record/a-controls/nop/install.sh',d/'install.sh')
        continue
    shutil.copy2(src/'solve.sh',d/'install.sh')
    shutil.copy2(src/'study.py',d/'study.py')
    code=(src/'exam.py').read_text()
    if name=='two_step':
        code=code.replace('take = can[uid]', 'take = (d<2) & can[uid]')
    if name=='strong_competent_baseline':
        # Condition on all visible data and budget the entire future
        # exposure for each population, marginalizing motion exactly.
        code=code.replace('grid = np.stack(left+right[-2::-1],1)','grid = np.ones((10,1))/10')
    if name=='pooled':
        code=code.replace('num,den = np.split(coeff,2)','num,den = coeff.reshape(2,3,4,-1).mean(1)')
    if name=='endpoint_reserve':
        code=code.replace('grid = np.stack(left+right[-2::-1],1)','grid = np.eye(10)[:,[0,-1]]')
    if name=='decoupled_or_static':
        code=code.replace('take = can[uid]', '''# Choose a scout by turnaround, then finish the same plane.
            x = self.data
            latency = x['seconds'][0,0].mean(-1)+x['lag']+x['extra'].mean(1)
            first = latency.argmin()
            other = 2-2*(first//2)
            third = other+latency[other:other+2].argmin()
            plan = [first,first^1,third,third^1]
            take = (j==plan[d]) & can[uid]''')
    if name=='standalone_bypass':
        shutil.copy2(a/'r1-record/a-controls/standalone_bypass/study.py',d/'study.py')
    else:
        assert code!=(src/'exam.py').read_text()
    (d/'exam.py').write_text(code)
