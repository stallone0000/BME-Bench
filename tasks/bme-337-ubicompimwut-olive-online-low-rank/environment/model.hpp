#pragma once

#include "config.hpp"
#include "matrix.hpp"
#include <array>

namespace assist {

class Policy {
public:
    explicit Policy();

    void configure(const float* gains, float gate, int rank);

    VectorXf forward(const VectorXf& state);

    float   last_alpha()     const { return alpha_t_; }
    int     last_rank()      const { return r_t_; }
    float   last_complexity()const { return c_t_; }

    MatrixXf& A() { return A_t_; }
    MatrixXf& B() { return B_t_; }
    const MatrixXf& A() const { return A_t_; }
    const MatrixXf& B() const { return B_t_; }

    const MatrixXf& W1() const { return W1_; }
    const VectorXf& b1() const { return b1_; }
    const MatrixXf& W2() const { return W2_; }
    const VectorXf& b2() const { return b2_; }
    const MatrixXf& W3() const { return W3_; }
    const VectorXf& b3() const { return b3_; }

    const VectorXf& cached_h1()    const { return h1_; }
    const VectorXf& cached_h2()    const { return h2_; }
    const VectorXf& cached_state() const { return s_; }

    void clamp_residual();

private:

    MatrixXf W1_;
    VectorXf b1_;
    MatrixXf W2_;
    VectorXf b2_;
    MatrixXf W3_;
    VectorXf b3_;

    MatrixXf A_t_;
    MatrixXf B_t_;

    float alpha_t_  = 0.0f;
    float c_t_      = 0.0f;
    int   r_t_      = R_MIN;

    VectorXf s_;
    VectorXf h1_;
    VectorXf h2_;

    int select_rank(float c) const;
};

}
