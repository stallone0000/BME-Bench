#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
docker run --rm -i --network none --cpus=2 --memory=3g --memory-swap=3g \
  -v "$PWD/../../tasks/$id/tests:/tests:ro" -v "$PWD/B-PROJECTION-PROBE.sh:/probe.sh:ro" \
  "bmebench-a-$id:dev" bash -eu <<'INNER'
sha256sum -c /tests/core.sha256
cat > src/ForceDrivenRegistration.cpp <<'CPP'
#include "Model.h"
#include <iostream>
#include <stdexcept>
bool ForceDrivenRegistration::update(int) {
    size_t index=0;
    for (const auto& cloud: clouds) for(int j=0;j<cloud.rows();++j) {
        const auto& h=hits.at(index++);
        Vector3d q=cloud.row(j), p=q+h.residual;
        Vector3d reconstructed=Vector3d::Zero();
        for(int k=0;k<3;++k) reconstructed+=h.weights[k]*X.row(faces(h.face,k)).transpose();
        if(h.weights.minCoeff() < -1e-10 || std::abs(h.weights.sum()-1)>1e-10 ||
           (p-reconstructed).norm()>1e-8) throw std::runtime_error("invalid barycentric hit");
        // Independently minimize over the whole surface using planar interiors and segments.
        double best=1e100;
        for(int i=0;i<faces.rows();++i) {
            Vector3d a=X.row(faces(i,0)), b=X.row(faces(i,1)), c=X.row(faces(i,2));
            Vector3d normal=(b-a).cross(c-a).normalized();
            bool inside=true;
            for(int k=0;k<3;++k) {
                Vector3d v=X.row(faces(i,k)), edge=X.row(faces(i,(k+1)%3)).transpose()-v;
                if(edge.cross(q-v).dot(normal)<0) inside=false;
                double t=std::clamp(edge.dot(q-v)/edge.squaredNorm(),0.,1.);
                best=std::min(best,(q-v-t*edge).squaredNorm());
            }
            if(inside) best=std::min(best,std::pow(normal.dot(q-a),2));
        }
        if(std::abs(std::sqrt(best)-h.residual.norm())>1e-8) throw std::runtime_error("wrong nearest distance");
        if(index==1 && q==Vector3d(0,0,53) && (p-Vector3d(0,0,50)).norm()>1e-8)
            throw std::runtime_error("wrong pole");
    }
    std::cerr<<index<<" hits passed\n";
    return false;
}
CPP
make -s -j1
sed -n '/^import numpy as np$/,/^EOF$/{ /^EOF$/!p; }' /probe.sh > /tmp/probe.py
python3 /tmp/probe.py > /tmp/case
./register </tmp/case >/dev/null
PYTHONPATH=/tests python3 - <<'PY'
from phantom import design,generate
import subprocess
for i in range(len(design)):
    subprocess.run(['./register'],input=generate(i)[0],stdout=subprocess.DEVNULL,check=True)
PY
INNER
