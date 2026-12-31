"""Prepare the tilt-only comparator with its own smaller normal equations."""
from pathlib import Path
import shutil
here = Path(__file__).resolve().parent
sol = here.parents[1]/'tasks'/here.name/'solution'
dst = here/'a-controls/planar'
shutil.copyfile(sol/'mapping.py',dst/'mapping.py')
s=(sol/'tracking.py').read_text()
for a,b in [('u, v, u*u+v*v, u*u-v*v, u*v','u, v'),('drift=np.zeros(6)','drift=np.zeros(3)'),('params = np.zeros(8)','params = np.zeros(5)'),('2., 2., 5., 5., 8., .15','2., 2., .15'),('J = np.zeros((14,','J = np.zeros((11,'),('6:12','6:9'),('params[:6]','params[:3]'),('C[12:]','C[9:]'),('params[6]','params[3]'),('params[7]','params[4]'),('inc[12]','inc[9]')]:
    assert a in s
    s=s.replace(a,b)
(dst/'tracking.py').write_text(s)
