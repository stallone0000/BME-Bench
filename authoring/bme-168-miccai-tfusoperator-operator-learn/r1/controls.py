from pathlib import Path
import shutil
a=Path(__file__).resolve().parents[1]
src=a.parents[1]/'tasks'/a.name/'solution'
for name in ('strong_competent_baseline','decoupled_or_static','standalone_bypass'):
    dst=a/'a-controls'/name
    for p in src.iterdir():
        if p.is_file():
            shutil.copy(p,dst/p.name)
    if name=='strong_competent_baseline':
        p=dst/'inverse.py'
        s=p.read_text().replace('        cov[:16,:16]=self.cov','        # Condition on the last endpoint as fixed in this step.')
        p.write_text(s)
    if name=='decoupled_or_static':
        p=dst/'model.inc'
        p.write_text('''    def calibrate(self, case, kernel):
        from inverse import recover
        if case['epoch']==0:
            self.fixed=recover(case,kernel)
        return self.fixed
''')
        p=dst/'inverse.py'
        p.write_text(p.read_text().split('@lru_cache')[0])
    if name=='standalone_bypass':
        p=dst/'decoder.inc'
        s=p.read_text().replace('env=raw.numpy().reshape(3,16,-1).transpose(0,2,1).clip(0,1)','''# Analytic plate transmission based on the partial-volume CT integral.
        thickness=case['ct'].mean((1,2,3))*12.
        loss=np.exp(-.13*thickness*case['hz'][:,None]/4.e5)
        env=case['ff'].reshape(3,16,-1).transpose(0,2,1)*loss[:,None]''')
        p.write_text(s)
        (dst/'standalone.py').unlink(missing_ok=True)
