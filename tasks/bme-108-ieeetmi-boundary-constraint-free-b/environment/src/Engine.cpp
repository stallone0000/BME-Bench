#include "Engine.h"
#include <iostream>
#include <iomanip>
#include <stdexcept>

void ForceDrivenRegistration::match() {
    hits.clear();
    for (int k=0; k<frames; ++k) {
        m_updateNodePositions = Map<VectorXd>(X.data(),3*n) + U.col(0) + phase[k]*U.col(1);
        Map<Points> Y(m_updateNodePositions.data(),n,3);
        vector<Vector3d> normals(faces.rows());
        for (int i=0; i<faces.rows(); ++i) {
            Vector3d a=Y.row(faces(i,0)), b=Y.row(faces(i,1)), c=Y.row(faces(i,2));
            normals[i]=(b-a).cross(c-a).normalized();
            for(int d=0;d<3;++d) {
                bounds[i][d]=min({a[d],b[d],c[d]});
                bounds[i][d+3]=max({a[d],b[d],c[d]});
            }
        }
        for (int i=0; i<clouds[k].rows(); ++i) {
            Vector3d q=clouds[k].row(i);
            Pt3D point{q.x(),q.y(),q.z(),1}, closestPt{};
            double distance;
            Hit h;
            h.frame=k;
            ClosestPoint(point,closestPt,h.weights.data(),distance,h.face);
            if (h.face<0) throw runtime_error("invalid projection");
            h.residual = Vector3d(closestPt.x,closestPt.y,closestPt.z)-q;
            h.normal=normals[h.face];
            hits.push_back(h);
        }
    }
}

void ForceDrivenRegistration::solve(istream& in, ostream& out) {
    int nt,nf;
    in >> n >> ns >> nt >> nf >> frames >> modulus >> poisson >> tau;
    auto read = [&](auto& m,int rows,int cols) {
        m.resize(rows,cols);
        for (int i=0;i<rows;i++) for(int j=0;j<cols;j++) in >> m(i,j);
    };
    read(axis,2,3);
    read(X,n,3);
    read(tets,nt,4);
    read(faces,nf,3);
    phase.resize(frames);
    sigma.resize(frames);
    clouds.resize(frames);
    for(int k=0;k<frames;k++) {
        int count;
        in >> phase[k] >> sigma[k] >> count;
        read(clouds[k],count,3);
    }
    vector<Element> elems(nt);
    m_nMatchingSurfaceElements=nf;
    m_MatchingSurfaceElements.resize(nf);
    bounds.resize(nf);
    for(int i=0;i<nt;i++) for(int j=0;j<4;j++) elems[i].nodeIDs[j]=tets(i,j);
    for(int i=0;i<nf;i++) for(int j=0;j<3;j++) m_MatchingSurfaceElements[i].nodeIDs[j]=faces(i,j);
    VectorXd x=X.col(0), y=X.col(1), z=X.col(2);
    m_PreOpModel = {x.data(),y.data(),z.data(),elems.data(),n,nt};
    m_FEM.setup(m_PreOpModel,modulus,poisson,true);
    VectorXd m_u=VectorXd::Zero(3*n);
    m_FEM.calculateStiffnessMatrix(m_u,m_K);
    m_K.diagonal().head(3*ns).array() += tau;
    m_solver.compute(m_K);
    if (m_solver.info()!=Success) throw runtime_error("invalid stiffness");
    force=MatrixXd::Zero(3*n,2);
    U=force;
    initialize();
    for(int it=0;it<28;++it) {
        U=m_solver.solve(force);
        match();
        if (!update(it)) break;
    }
    U=m_solver.solve(force);
    out << setprecision(17) << force << '\n' << U << '\n';
}

int main() {
    cin.exceptions(ios::failbit | ios::badbit);
    ForceDrivenRegistration reg;
    reg.solve(cin,cout);
}
