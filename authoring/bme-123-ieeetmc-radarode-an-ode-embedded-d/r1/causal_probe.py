"""Probe the same server transport using a synthetic client at the real edit boundary."""
import sys, pathlib, os, subprocess,tempfile, time,select
import numpy as np
from nets.readout import cycles
sys.path.insert(0,'/tests')
from phantom import session
source=pathlib.Path('/tests/grade.py').read_text()
exec(source[:source.index('try: run(Path')])
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    stage(root)
    for name,suffix in [
        ('decoder','''        self.index = getattr(self, 'index', -1)+1
        return self.index, float(radar[0,0])
'''),
        ('ODE_solver','''        import numpy as np
        if not hasattr(self, "past_outputs"):
            self.past_outputs = []
        for prev in self.past_outputs:
            prev.fill(np.nan)
        out = np.zeros((12,3))
        out[:,0] = 100.+np.arange(12)*120
        out[:,1] = x[0]*.1
        out[:,2] = x[1]
        self.past_outputs.append(out)
        return out
''')]:
        path=root/'nets'/(name+'.py')
        mark='        # EDIT BELOW\n'
        path.write_text(path.read_text().split(mark)[0]+mark+suffix)
    proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
                          extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        outputs=[]
        for j in range(2):
            for epoch,(x,q,h,truth) in enumerate(session(0,j)):
                x[0,0]=.5*epoch-1
                y=predict(proc,x,q,h)
                outputs.append(y)
                assert (y[:,1]==.1*epoch).all() and (y[:,2]==x[0,0]).all()
                assert np.isfinite(outputs).all()
        print('8 committed arrays survived reference mutation. Epoch state reset for session two.')
    finally:
        proc.stdin.close()
        assert proc.wait()==0
    beats=np.vstack([y for j in range(40) for _,_,_,y in session(1,j)])
    z=cycles(np.vstack((beats,beats)))
    for idx in (0,1,21,39):
        a=slice(idx*48,idx*48+48)
        assert np.array_equal(z[a],cycles(beats[a]))
    print('Bitwise agreement of batched and session-wise readout on 192 true beats.')
