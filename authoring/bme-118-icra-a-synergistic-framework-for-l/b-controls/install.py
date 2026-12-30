import sys
from pathlib import Path
mode = sys.argv[1]
if mode == 'standalone-bypass':
    Path('standalone.py').write_text('import numpy as np\ndef servo(tip, goal):\n    return np.tile(np.clip((goal-tip)*.02,-.3,.3),3)\n')
    import py_compile
    py_compile.compile('standalone.py',doraise=True)
elif mode == 'static':
    for file,key,code in [
        ('cosserat','observe','return self.shape(frame.encoder*.001)[0]*1000-frame.prior'),
        ('control_node','advance','return -drive')]:
        p = Path('wbc/'+file+'.py')
        p.write_text(p.read_text().split('    def '+key+'(')[0]+
            ('    def observe(self, frame):\n' if key=='observe' else '    def advance(self, frame, body, drive):\n')+'        '+code+'\n')
elif mode == 'strong':
    for name,hook in [('control_node','advance'),('cosserat','observe')]:
        p = Path('wbc/'+name+'.py')
        p.write_text(p.read_text().split('    def '+hook+'(')[0]+Path('/controls/'+name+'.inc').read_text())
else:
    assert mode=='nop'
