#pragma once
#include "Engine.h"

struct Basis {
    MatrixXd loads;
    Matrix<double,Dynamic,Dynamic,RowMajor> motion;
};
struct LoadFit {
    Basis b[2];
    VectorXd coefficients;
};
