#pragma once
#include "FEM3DD.h"
#include <any>
#include <array>
#include <algorithm>
#include <vector>

using namespace Eigen;
using Points = Matrix<double, Dynamic, 3, RowMajor>;

struct Hit {
    int frame, face;
    Vector3d weights, residual, normal;
};

class ForceDrivenRegistration {
    Mesh m_PreOpModel;
    FEM3DD m_FEM;
    int m_nMatchingSurfaceElements;
    vector<Element> m_MatchingSurfaceElements;
    vector<array<double,6>> bounds;
    VectorXd m_updateNodePositions;
    void ClosestPoint(Pt3D, Pt3D&, double*, double&, int&);
    void match();

    // Accessible from the two editable method definitions.
    int n, ns, frames;
    double modulus, poisson, tau;
    Points X, axis;
    MatrixXi faces, tets;
    VectorXd phase, sigma;
    vector<Points> clouds;
    SparseMatrix<double> m_K;
    SimplicialLDLT<SparseMatrix<double>> m_solver;
    MatrixXd force, U;
    vector<Hit> hits;
    std::any state;
    void initialize();
    bool update(int iteration);
public:
    void solve(istream& input, ostream& output);
};
