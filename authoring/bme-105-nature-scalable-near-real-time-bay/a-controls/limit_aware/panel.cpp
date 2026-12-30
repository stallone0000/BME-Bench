#include "api.h"

#include <array>
#include <numeric>
#include <random>

namespace forest {
namespace {
using Loss = std::array<double,4>;
using Matrix = std::vector<Row>;

// Center at the corrected posterior. Each feature space has its own scale.
auto kernels(const std::vector<Draw>& draws, int b, int t) -> std::vector<Loss> {
  int n = std::ssize(draws);
  Row w(n);
  double high = draws.front().log_ratio;
  for (auto& draw : draws) high = std::max(high,draw.log_ratio);
  for (int i=0; i<n; ++i) w[i] = std::exp(draws[i].log_ratio-high);
  double sum = std::accumulate(w.begin(),w.end(),0.);
  for (auto& x : w) x /= sum;
  // Report period averages on the observation grid and their joint fluctuations.
  Matrix exposure(n,Row(3*b));
  Row mean(3*b);
  for (int i=0; i<n; ++i) {
    for (int c=0; c<b; ++c) {
      for (int h=0; h<3; ++h) {
        int lo = h*t/3, hi = (h+1)*t/3;
        double& e = exposure[i][3*c+h];
        for (int j=lo; j<hi; ++j) e += draws[i].joint[c*t+j];
        e /= hi-lo;
        mean[3*c+h] += w[i]*e;
      }
    }
  }
  std::vector<Loss> gram(n*n);
  for (int axis=0; axis<4; ++axis) {
    Matrix block(n);
    for (int i=0; i<n; ++i) {
      const auto& e = exposure[i];
      auto& x = block[i];
      if (axis==0) {
        for (int c=0; c<b; c+=2)
          for (int h=0; h<3; ++h)
            x.push_back(e[3*c+h]+e[3*c+3+h]);
      } else if (axis==1) {
        for (int h=0; h<t; ++h) {
          double positive = 0;
          for (int c=1; c<b; c+=2) positive += draws[i].joint[c*t+h];
          x.push_back(positive);
        }
      } else if (axis==2) {
        for (int j=0; j<3*b; ++j) {
          double d = e[j]-mean[j];
          x.push_back(d*d);
        }
      } else {
        for (int c=0; c<b; ++c)
          x.push_back(e[3*c+2]-e[3*c]);
      }
    }
    int dim = std::ssize(block[0]);
    Row center(dim);
    for (int i=0; i<n; ++i)
      for (int j=0; j<dim; ++j) center[j] += w[i]*block[i][j];
    double scale = 0;
    for (int i=0; i<n; ++i) {
      auto& x = block[i];
      for (int j=0; j<dim; ++j) x[j] -= center[j];
      scale += w[i]*std::inner_product(x.begin(),x.end(),x.begin(),0.);
    }
    for (int i=0; i<n; ++i) {
      for (int j=0; j<=i; ++j) {
        auto& x = block[i];
        double d = std::inner_product(x.begin(),x.end(),block[j].begin(),0.);
        gram[i*n+j][axis] = gram[j*n+i][axis] = d/std::max(1e-15,scale);
      }
    }
  }
  return gram;
}

constexpr Loss target{.0435,.0444,.161,.0393};
Loss cap;
auto objective(Loss loss) -> double {
  double sum = 0;
  for (int a=0; a<4; ++a) {
    double ratio = loss[a]/target[a];
    double excess = std::max(loss[a]/cap[a]-0.95,0.);
    sum += ratio*ratio + 12*excess*excess;
  }
  return sum;
}

// Inner products with each of the three partial sums support exact exchanges.
struct Panel {
  int n, first;
  const std::vector<Loss>& gram;
  std::vector<int> ids;
  std::vector<Loss> dots;
  Loss loss{};
  Panel(int n, int first, const std::vector<Loss>& gram, std::vector<int> order)
      : n(n), first(first), gram(gram), ids(std::move(order)), dots(3*n) {
    for (int h=0; h<3; ++h) {
      int k = first<<h;
      for (int i=0; i<k; ++i)
        for (int j=0; j<n; ++j)
          for (int a=0; a<4; ++a)
            dots[h*n+j][a] += gram[ids[i]*n+j][a];
      for (int i=0; i<k; ++i)
        for (int a=0; a<4; ++a) loss[a] += dots[h*n+ids[i]][a]/(3*k);
    }
  }

  auto trial(int i, int j) const -> Loss {
    int x = ids[i], y = ids[j];
    auto next = loss;
    for (int h=0; h<3; ++h) {
      int k = first<<h;
      if (i>=k || j<k) continue;
      for (int a=0; a<4; ++a) {
        double norm = gram[x*n+x][a]+gram[y*n+y][a]-2*gram[x*n+y][a];
        next[a] += (norm+2*(dots[h*n+y][a]-dots[h*n+x][a]))/(3*k);
      }
    }
    return next;
  }

  auto exchange(int i, int j, Loss next) -> void {
    int x = ids[i], y = ids[j];
    for (int h=0; h<3; ++h) {
      int k = first<<h;
      if (i>=k || j<k) continue;
      for (int l=0; l<n; ++l)
        for (int a=0; a<4; ++a)
          dots[h*n+l][a] += gram[y*n+l][a]-gram[x*n+l][a];
    }
    std::swap(ids[i],ids[j]);
    loss = next;
  }

  auto polish() -> void {
    for (;;) {
      double best = objective(loss)-1e-12;
      int u=-1,v=-1;
      for (int i=0; i<4*first; ++i)
        for (int j=i+1; j<n; ++j) {
          double val = objective(trial(i,j));
          if (val<best) {
            best = val;
            u = i;
            v = j;
          }
        }
      if (u<0) return;
      exchange(u,v,trial(u,v));
    }
  }
};

}  // namespace

auto select_panel(const std::vector<Draw>& draws, int bundles, int probes, int first)
    -> std::vector<int> {
  int n = std::ssize(draws);
  cap = bundles==12 ? Loss{.038,.0475,.139,.0374} :
        bundles==14 ? Loss{.0538,.0557,.1835,.0365} :
                      Loss{.0692,.0593,.270,.0691};
  auto gram = kernels(draws,bundles,probes);
  std::mt19937 rng(719103);
  std::vector<int> order(n),best;
  std::iota(order.begin(),order.end(),0);
  double record = 1e100;
  // Forward selection on the corrected and scaled joint residual.
  std::vector<Loss> residual(n);
  Loss sum{};
  for (int i=0; i<4*first; ++i) {
    int pick = -1;
    double best_cost = 1e100;
    Loss chosen{};
    for (int j=i; j<n; ++j) {
      int y = order[j];
      Loss r = sum;
      for (int a=0; a<4; ++a)
        r[a] += 2*residual[y][a]+gram[y*n+y][a];
      auto scaled = r;
      for (auto& z : scaled) z /= (i+1);
      if (objective(scaled)<best_cost) {
        best_cost = objective(scaled);
        pick = j;
        chosen = r;
      }
    }
    sum = chosen;
    std::swap(order[i],order[pick]);
    for (int j=0; j<n; ++j)
      for (int a=0; a<4; ++a)
        residual[j][a] += gram[order[i]*n+j][a];
  }

  // Full best-improvement exchanges including across prefix boundaries.
  for (int run=0; run<24; ++run) {
    if (run) std::shuffle(order.begin(),order.end(),rng);
    Panel p(n,first,gram,order);
    p.polish();

    if (objective(p.loss)<record) {
      best = p.ids;
      record = objective(p.loss);
    }
  }
  best.resize(4*first);
  return best;
}
}
