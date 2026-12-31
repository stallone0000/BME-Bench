// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Modified 2D ionic kernel. Serial arrays replace distributed storage.
#include "poly_utils.h"
struct ModelParameters {
  double Cm               = 1e-2;
  double sigma            = 12e-2;
  double kappa            = 19.5;
  double epsilon          = 40.;
  double gamma            = 0.1;
  double a                = 1.3e-2;
};
struct IonicModel {
  ModelParameters param;
  double Iion(const double u_old, const double w) const
{
  return param.kappa * u_old * (u_old - param.a) * (u_old - 1.0) + w;
}
  void update_w_and_ion(int count, double dt,
                       const double *locally_relevant_solution_pre,
                       const double *locally_relevant_w0_pre,
                       double *locally_relevant_w0_current, double *ion_at_dofs) {
    for (int i=0;i<count;i++)
    {
      locally_relevant_w0_current[i] =
        (locally_relevant_w0_pre[i] +
         dt * param.epsilon * locally_relevant_solution_pre[i]) /
        (1. + dt * param.gamma * param.epsilon);

      // Evaluate ion at u_n, w_{n+1}
      ion_at_dofs[i] =
        Iion(locally_relevant_solution_pre[i], locally_relevant_w0_current[i]);
    }
}

};
extern "C" void ionic(int count, double dt, double *u, double *w, double *next, double *ion) {
    IonicModel().update_w_and_ion(count,dt,u,w,next,ion);
}
extern "C" void labels(int n, int *out) {
    int k=0;
    for (auto &group : sheet::partition(n)) {
        for (auto id : group) out[id]=k;
        ++k;
    }
}
