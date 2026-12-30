import numpy as np, copy
from pathlib import Path
src=Path('/src/Simulations')
s=(src/'lookup_tables.py').read_text()
raw=Path('/src/Configs/doseTopas_170MeV.mha').read_bytes().split(b'ElementDataFile = LOCAL\n')[1]
img=np.frombuffer(raw,'<f4').reshape(70,220,360).T.astype(float)
exec('class Lookups:\n'+s[s.index('    def hu_to_rsp'):s.index('    def get_lookups')].replace('img, header = mpio_load(path)','img = path'))
l=Lookups()
l.hu_to_rsp()
l.lookup_id_sigma(img)
assert np.isfinite(l.sigma).all() and l.id_wed.argmax()==194
np.savetxt('Simulations/beam.dat',np.c_[l.id_wed,l.sigma],fmt='%.13g')
Path('Simulations/lookup_tables.py').write_text('''import numpy as np
from pathlib import Path


class Lookups:
    def __init__(self):
        Lookups.hu_to_rsp(self)
        self.hu_to_rsp = np.array(self.hu_to_rsp)
        self.id_wed, self.sigma = np.loadtxt(Path(__file__).with_name("beam.dat")).T

'''+s[s.index('    def hu_to_rsp'):s.index('    def lookup_id_sigma')].replace(next(x for x in s.splitlines(True) if x.startswith('        # from the paper')),''))
s=(src/'SimuPT.py').read_text()
body=s[s.index('    def generate_beam'):s.index('    def breath_deformation')].replace('torch.', 'np.').replace('np.arange(0, self.lookup_ID.shape[0])','self.knots').replace('np.arange(0, self.lookup_sigma.shape[0])','self.knots')
Path('Simulations/SimuPT.py').write_text('''import numpy as np
from Simulations.lookup_tables import Lookups


class Environment:
    def __init__(self):
        self.looks = Lookups()
        self.lookup_ID, self.lookup_sigma = self.looks.id_wed, self.looks.sigma
        self.HU_to_RSP = self.looks.hu_to_rsp
        self.knots = np.arange(len(self.lookup_ID))

    interpolate = staticmethod(np.interp)

'''+body+'''    def breath_shift(self, case, points):
        """Return scenario dose columns in the reference anatomy."""
        raise NotImplementedError
''')
s=Path('/src/TimeCalculation/SVB.py').read_text()
Path('TimeCalculation/SVB.py').write_text('import numpy as np\n\n\n'+s[s.index('class Point'):s.index('    def __init__(self, path')]+'''    def get_time_point(self, case):
        """Expand available machine reservations into timed points."""
        raise NotImplementedError
''')
s=Path('/src/WeightOptimisation/Optimisation.py').read_text()
body=s[s.index('    def hard_radiation_criterion'):s.index('    def objective')].replace('torch.flatten','np.ravel').replace('torch.', 'np.').replace('.float()', '').replace('np.argsort(-circle_dose_grey)','np.argsort(-circle_dose_grey)')
Path('WeightOptimisation/Optimisation.py').write_text('''import numpy as np


class Optimisation:
    prescribed_gy = 10.

'''+body+'''    def otimizing_weights(self, case, beams):
        """Return one shared schedule and pulse intensities."""
        raise NotImplementedError
''')
