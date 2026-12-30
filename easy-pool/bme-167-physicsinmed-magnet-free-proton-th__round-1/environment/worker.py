"""Fixed integration driver for one planning case."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from TimeCalculation.SVB import OrderPoints_SVB, Point
from Simulations.SimuPT import Environment
from WeightOptimisation.Optimisation import Optimisation


def run(c):
    n, g = c['gates'].shape
    k = n*g*c['ranges'].shape[1]
    scenarios = len(c['traces'])
    points = OrderPoints_SVB().get_time_point(c)
    if len(points) != k or not all(isinstance(p, Point) for p in points):
        raise ValueError('Expected a flat sequence of timed Points')
    coords = np.array([(*p.coords(), p.t, p.sections) for p in points],float)
    model = Environment()
    beams = np.asarray(model.breath_shift(c,points),dtype=float)
    if beams.shape != (scenarios,k,len(c['lab'])):
        raise ValueError('Beam array shape')
    beams.setflags(write=False)
    solver = Optimisation()
    ids,w = map(np.asarray,solver.otimizing_weights(c,beams))
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or w.shape != (n,) or w.dtype.kind not in 'fiu':
        raise ValueError('Expected one integer index and real weight per slot')
    w = w.astype(float)
    if not np.all(ids//(k//n)==np.arange(n)) or not np.all((w>=0)&(w<=2.5)):
        raise ValueError('Invalid slot or weight')
    doses = np.einsum("si,siv->sv", c["live"] * w, beams[:,ids])
    solver.target_mask = c['lab']==0
    reports = [solver.hard_radiation_criterion(d) for d in doses]
    return coords,ids,w,doses,reports,beams


if __name__ == '__main__':
    with np.load(sys.argv[1],allow_pickle=False) as data:
        outputs = run(dict(data))
    with open(sys.argv[2],'wb') as f:
        for a in outputs:
            np.ascontiguousarray(a,dtype='<f8').tofile(f)
