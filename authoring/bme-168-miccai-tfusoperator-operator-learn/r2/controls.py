from pathlib import Path
import shutil
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
for name in ['strong_competent_baseline','decoupled_or_static','standalone_bypass']:
    d=a/'a-controls'/name
    shutil.copytree(t/'solution',d,dirs_exist_ok=True)
    p=d/'inverse.py'
    s=p.read_text()
    if name=='strong_competent_baseline':
        s=s[:s.index('# Optical paths')]+s[s.index('class Tracker:'):]
        s=s.replace('        self.state,self.cov=fuse(c,self.state,self.cov)\n','')
    if name=='decoupled_or_static':
        s=s[:s.index('def thermal_step')]+s[s.index('# Optical paths'):]
        s=s.replace('        self.temp=thermal_step(c,self.temp,k,d,a)\n','').replace("base=self.base+c['gain']@np.tanh(c['windows']@self.temp.ravel()/.55)","base=self.base")
    if name=='standalone_bypass':
        shutil.copyfile(a/'r1/controls/standalone_bypass/decoder.inc',d/'decoder.inc')
    p.write_text(s)
(a/'a-controls/nop/solve.sh').write_text('#!/bin/bash\nexit 0\n')
