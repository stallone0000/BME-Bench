from pathlib import Path
s=Path('current/recover.py').read_text()
s=s.replace("else smooth(z,h) > .025","else z > .16").replace("CTReconstructor.baseline = out.copy()", "CTReconstructor.baseline = out.copy()\n            CTReconstructor.material0 = self.material.copy()")
s=s.replace('strength = [.08,.06,.045,.03]', 'strength = [.055,.025,.012,.008]').replace('cost += regularize(f,grad,roughness,eps,power)','''if follow:
            cost += regularize(f-CTReconstructor.material0,grad,roughness,eps,power)
        else:
            cost += regularize(f,grad,roughness,eps,power)''')
s=s.replace("width = [.04,.012,.005,.002]","width = [.04,.012,.005,.00065]")
Path('improved/recover.py').write_text(s)
