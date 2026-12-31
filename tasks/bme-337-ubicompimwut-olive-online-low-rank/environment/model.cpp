#include "model.hpp"
#include <fstream>
#include <algorithm>
#include <cassert>
#include <cstring>

namespace assist {

Policy::Policy() {
    W1_ = MatrixXf::Zero(D, STATE_DIM);
    b1_ = zeros_bias(D);
    W2_ = MatrixXf::Zero(D, D);
    b2_ = zeros_bias(D);
    W3_ = MatrixXf::Zero(ACTION_DIM, D);
    b3_ = zeros_bias(ACTION_DIM);
    A_t_ = MatrixXf::Zero(D, R_MAX);
    B_t_ = MatrixXf::Zero(D, R_MAX);
    // Opposite ReLU pairs implement signed phase channels.
    for (int j=0; j<R_MAX; ++j) {
        int leg = (j/2)%2;
        int axis = 2*(j/4) + j%2;
        for (int k=0; k<2; ++k) {
            int i = 2*j+k, sign = 1-2*k;
            W1_(i,axis) = sign;
            if (j<4 && j%2==0) {
                W2_(i,i) = leg ? -0.6f : 0.6f;
                W2_(i,i^1) = -W2_(i,i);
            }
            W3_(leg,i) = sign*5;
            B_t_(i,j) = sign*0.5f;
        }
    }
}

void Policy::configure(const float* gains, float gate, int rank) {
    alpha_t_ = gate;
    c_t_ = (rank-2)/16.f;
    r_t_ = select_rank(c_t_);
    for (int j=0; j<R_MAX; ++j) {
        A_t_(2*j,j) = gains[j]*0.4f;
        A_t_(2*j+1,j) = -gains[j]*0.4f;
    }
}

int Policy::select_rank(float c) const {

    int idx = static_cast<int>(c * static_cast<float>(RANK_CANDIDATES.size()));
    idx = std::clamp(idx, 0, static_cast<int>(RANK_CANDIDATES.size()) - 1);
    return RANK_CANDIDATES[idx];
}

VectorXf Policy::forward(const VectorXf& state) {
    s_ = state;

    h1_ = relu(W1_ * state + b1_);
    VectorXf code = B_t_.leftCols(r_t_).transpose() * h1_;
    h2_ = relu(W2_ * h1_ + alpha_t_ * (A_t_.leftCols(r_t_) * code) + b2_);

    VectorXf a = W3_ * h2_ + b3_;
    a = a.cwiseMax(TORQUE_MIN).cwiseMin(TORQUE_MAX);

    return a;
}

void Policy::clamp_residual() {

    A_t_ = clamp_frobenius(A_t_, DELTA_W_MAX);
    B_t_ = clamp_frobenius(B_t_, DELTA_W_MAX);
}

}
