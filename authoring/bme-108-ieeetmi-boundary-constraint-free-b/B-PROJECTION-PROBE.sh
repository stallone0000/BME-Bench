#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
id=bme-108-ieeetmi-boundary-constraint-free-b; t=tasks/$id; a=authoring/$id; 
d=$(mktemp -d); trap 'python3 -c "import shutil,sys;shutil.rmtree(sys.argv[1])" "$d"' EXIT; cp -r $t/environment/* "$d/"
cat > "$d/src/ForceDrivenRegistration.cpp" <<'EOF'
#include "Model.h"
#include <iostream>
bool ForceDrivenRegistration::update(int){
 auto &h=hits.front();
 cerr<<"face "<<faces.row(h.face)<<" weights "<<h.weights.transpose()<<" residual "<<h.residual.transpose()<<" distance "<<h.residual.norm()<<endl;
 return false;
}
EOF
cat > "$d/probe.py" <<'EOF'
import numpy as np
from scipy.spatial import Delaunay
r=np.random.default_rng(108)
p=r.normal(size=(300,3))
p/=np.linalg.norm(p,axis=1)[:,None]
a=np.arange(6)*np.pi/3
x=np.vstack(([0,0,50],np.c_[25*np.cos(a),25*np.sin(a),np.full(6,46)],p[p[:,2]<.7][:153]*[100,70,50],r.uniform(-1,1,(80,3))*[45,30,22]))
m=Delaunay(x)
f=m.convex_hull
assert set(f.flatten())==set(range(160))
print(len(x),160,len(m.simplices),len(f),6,1,.47,.01)
print('0 0 1 0 1 0')
for v in x:print(*v)
for t in m.simplices:
 if np.linalg.det(x[t[1:]]-x[t[0]])<0:t=t[[0,2,1,3]]
 print(*t)
for tri in f:
 u,v,w=x[tri]
 if np.cross(v-u,w-u)@u<0:tri=tri[::-1]
 if 0 in tri:tri=np.roll(tri,1-np.argmin(tri))
 print(*tri)
for h in [-1,1,.2,-.3,.6,-.7]:
 print(h,1,100)
 print(0,0,53)
 for pt in x[:99]+r.normal(size=(99,3)):print(*pt)
EOF
docker run --rm --network none -v "$d:/work" -w /work bmebench-base-physics-robotics:arm64 bash -ec 'python3 probe.py > case; head -1 case; make -s -j2; ./register <case >/dev/null; sed -i "125s|-e / c|-d / a|" src/Projection.cpp; make -s; ./register <case >/dev/null'
