import io
from pathlib import Path
import sys, subprocess, os, json, hashlib, time, resource
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

root = Path(__file__).parent
sys.path.insert(0, str(root))
from phantom import generate, REGIMES
package = Path('/workspace/surface_mesh_analysis')
src = (package/'registration.py').read_bytes()
prefix = src.split(b'def initialize(')[0]
shell = (package/'shell_strain.py').read_bytes()
assert hashlib.sha256(prefix).hexdigest() == '847ab39bc6d3e30e4f183ba7084abb37319fbd4da7ffa99f0025419c70dd1e97'
assert hashlib.sha256(shell).hexdigest() == 'ff0899a84a394e238506d0d76134c01b9c2601bbc620b23e23cbc594e711481f'
trusted = {}
exec(prefix, trusted)
exec(shell, trusted)
names = ['motion','normal','area','principal','hot']
limits = np.array([.059,.0148,.0195,.0155,.0231])
caps = np.array([.064,.0166,.02425,.02075,.033])
repeats = 10
seed = 71824063


def strain(x, y, faces):
    def mesh(vertices):
        p = vtk.vtkPoints()
        p.SetData(numpy_to_vtk(vertices, deep=True))
        cells = vtk.vtkCellArray()
        cells.SetData(3,numpy_to_vtkIdTypeArray(faces.ravel(), deep=True))
        m = vtk.vtkPolyData()
        m.SetPoints(p)
        m.SetPolys(cells)
        return m
    poly = trusted['calculate_large_deformation_strain_from_polydata'](mesh(x),mesh(y))
    data = poly.GetPointData()
    return (vtk_to_numpy(data.GetArray("ArealStrain")).copy(),
            vtk_to_numpy(data.GetArray("Principal_Strains"))[:,0].copy())


def crosses(x, f):
    a,b,c = x[f].transpose(1,0,2)
    return np.cross(b-a,c-a)



def simple_boundary(x, faces):
    # For a consistently oriented triangulated disk, test non-neighboring
    # edges of the single boundary. Interior edges occur in pairs.
    edges = np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
    unique,count = np.unique(edges,axis=0,return_counts=True)
    u,v = unique[count==1].T
    a,b = x[u,:2],x[v,:2]
    delta = b-a
    def side(target):
        r = target[None]-a[:,None]
        return delta[:,None,0]*r[:,:,1]-delta[:,None,1]*r[:,:,0]
    low,high = np.minimum(a,b),np.maximum(a,b)
    overlap = (high[None]>=low[:,None]).all(2)
    straddle = (side(a)*side(b)<=0) & overlap
    disjoint = (u[:,None]!=u)&(v[:,None]!=v)&(u[:,None]!=v)&(v[:,None]!=u)
    return not (disjoint & straddle & straddle.T).any()


def evaluate(d, truth, initial, pred):
    x, f = d['md'], d['faces']
    ref = crosses(x,f)[:,2]
    ratio = crosses(pred,f)[:,2]/ref
    start = np.linalg.norm(initial-truth,axis=1).mean()
    safety = [float(start),float(ratio.min()),float(ratio.max()),float(simple_boundary(pred, f))]
    normal = np.zeros_like(truth)
    np.add.at(normal,f,crosses(truth,f)[:,None,:])
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    err = pred-truth
    a,p = strain(x,truth,f)
    b,q = strain(x,pred,f)
    hot = np.argsort(-p,kind='stable')[:int(np.ceil(.2*len(p)))]
    return [np.linalg.norm(err,axis=1).mean(),abs((err*normal).sum(1)).mean(),
            abs(a-b).mean(),abs(p-q).mean(),abs(p[hot]-q[hot]).mean()],safety


def run():
    start = time.monotonic()
    order = np.random.default_rng(seed).permutation(len(REGIMES)*repeats)
    scores = np.empty((len(REGIMES),repeats,len(names)))
    safety = np.empty((*scores.shape[:2],4))
    p = subprocess.Popen([sys.executable,'-IB','-c',(root/'worker.py').read_text(),str(len(order))],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd='/',user=60001,group=60001,extra_groups=[],
        env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HOME='/nonexistent'))
    def send(array):
        buffer = io.BytesIO()
        np.save(buffer,array,allow_pickle=False)
        p.stdin.write(len(buffer.getvalue()).to_bytes(8,"little")+buffer.getvalue())
    def receive():
        p.stdin.flush()
        x = np.frombuffer(p.stdout.read(md.nbytes),np.float64).reshape(md.shape)
        assert np.isfinite(x).all() and abs(x).max() <= 100
        return x
    try:
        send(np.frombuffer(src,dtype=np.uint8))
        for idx in order:
            r,i = divmod(int(idx),repeats)
            d,y = generate(seed,r,i)
            cloud = d.pop('cloud')
            md = d['md']
            for a in d.values():
                send(a)
            init = receive()
            reg = trusted['Registration'](init,cloud,np.ptp(md[:,0])/21)
            for a in reg.patches():
                send(a)
            pred = receive()
            scores[r,i],safety[r,i] = evaluate(d,y,init,pred)
        p.stdin.close()
        assert p.wait(timeout=5)==0 and not p.stdout.read(1)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    assert np.isfinite(scores).all()
    per = scores.mean(1)
    pooled = per.mean(0)
    safe = (safety[:,:,0]<=.112)&(safety[:,:,1]>=.50)&(safety[:,:,2]<=1.80)&(safety[:,:,3]==1)
    ok = (per<=caps).all(1) & safe.all(1)
    passed = bool(ok.all() and (pooled<=limits).all())
    report = dict(pooled=pooled.tolist(), regimes=per.tolist(), safe=safe.all(1).tolist(),
        worst=[safety[:,:,0].max(),safety[:,:,1].min(),safety[:,:,2].max()],
        simple=bool(safety[:,:,3].all()), passed=passed, axes=names)
    Path('results.json').write_text(json.dumps(report,allow_nan=False))
    print(report)
    print('seconds',time.monotonic()-start,'peak KiB sum',sum(resource.getrusage(k).ru_maxrss for k in (0,-1)))
    Path('reward.txt').write_text('1.0\n' if passed else '0.0\n')


if __name__=='__main__':
    run()
