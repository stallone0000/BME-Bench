"""Exercise both CT edges with unequal end columns and an off-axis nozzle."""
import numpy as np
from TimeCalculation.SVB import OrderPoints_SVB
from Simulations.SimuPT import Environment
from ref_engine import ref_beams, validate_case_contract

hu = np.zeros((41, 31, 100), dtype=int)
hu[:, :, :35] = np.linspace(-600, 900, 41, dtype=int)[:, None, None]
shifts = np.array([-6.25, -2., -0.5, 0., 0.5, 6.25])
case = dict(hu=hu, vox=np.array([[-40,0,55], [40,0,55], [40,0,20], [-40,0,20]]),
            lab=np.array([0,1,2,2]), couch=np.array([[-40.,0.],[40.,0.]]),
            gates=np.zeros((2,1)), delay=np.zeros((2,2)), ranges=np.array([[38.,45.],[65.,75.]]),
            dwell=np.ones(2), clock=np.array([0.,1.]),
            traces=np.broadcast_to(shifts[:,None,None],(6,2,2)))
validate_case_contract(case)
for field in case.values():
    field.setflags(write=False)
points = OrderPoints_SVB().get_time_point(case)
actual = Environment().breath_shift(case,points)
expected = ref_beams(case)
np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
# Both out-of-field samples still receive measurable dose at the physical x.
assert min(expected[0,0,0], expected[-1,2,1]) > 1e-4
print('Max absolute edge error (Gy)',np.abs(actual-expected).max())
