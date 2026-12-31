"""Compare extracted operators to the pinned Python methods without hardware imports."""
import ast
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,'/workspace')
from geometry import SegmentedCloud, DepthCalculator

def methods(path,cls):
    tree = ast.parse(Path(path).read_text())
    body = next(n.body for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    return {f.name:f for f in body if isinstance(f,ast.FunctionDef)}

for upstream,clean,cls,func in [
 ('depth_calculator.py','/workspace/geometry.py','DepthCalculator','calculate_needle_tip_depth'),
 ('new_robot_controller.py','/tests/axis.py','RobotController','move_along_needle_axis')]:
    assert ast.dump(methods('/src/'+upstream,cls)[func]) == ast.dump(methods(clean,cls)[func])
    print(func,'AST match')

source = methods('/src/oct_point_cloud.py','OctPointCloud')
ns = {'np':np}
exec('class OctPointCloud:\n'+'\n'.join('    '+line for f in ('__init__','__find_first_occurrences','__get_depth_map') for line in ast.unparse(source[f]).splitlines()),ns)
rng = np.random.default_rng(606)
for count in (0,1,3,16,32,160,250,500,1200,4500,10000,50000):
    volume = np.zeros((5,224,160),np.uint8)
    volume[rng.integers(5,size=count),rng.integers(1,224,size=count),rng.integers(160,size=count)] = rng.integers(1,4,size=count)
    old,new=ns['OctPointCloud'](volume),SegmentedCloud(volume)
    for attr in ('needle_points','ilm_points','rpe_points'):
        assert np.array_equal(np.asarray(getattr(old,attr)).reshape(-1,3),getattr(new,attr))
    for layer in (2,3):
        assert np.array_equal(old._OctPointCloud__get_depth_map(layer),new.depth_map(layer))
print('12/12 cloud and map equivalence checks passed')
