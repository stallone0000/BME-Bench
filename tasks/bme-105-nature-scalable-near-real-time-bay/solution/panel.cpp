#include "api.h"

#include <array>
#include <numeric>
#include <random>

namespace forest {
namespace {
using Loss = std::array<double,5>;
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
  for (int axis=0; axis<5; ++axis) {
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
      } else if (axis==3) {
        for (int c=0; c<b; ++c)
          x.push_back(e[3*c+2]-e[3*c]);
      } else {
        for (int c=0; c<b; ++c)
          for (int d=0; d<b; ++d)
            x.push_back((e[3*c]-mean[3*c])*(e[3*d+2]-mean[3*d+2]));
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

// Mass is measured in units of one equally weighted history.
struct Cache {
  const Row& gram;
  int n,k;
  std::vector<int> ids;
  Row mass;
  double energy=0;

  double inner(int i,int j) const { return gram[ids[i]*n+ids[j]]; }
  double dot(int i) const {
    double s=0;
    for(int j=0;j<k;++j) s+=mass[j]*inner(i,j);
    return s;
  }
  void reset() {
    energy=0;
    for(int i=0;i<k;++i) energy+=mass[i]*dot(i);
  }
  // Replace slot i with candidate c and redistribute between i and j.
  template<class Accept>
  void move(int i,int j,int c,Accept accept) {
    double old=mass[i];
    double change=0;
    if(i!=c) {
      change=old*(2*(dot(c)-dot(i))+old*(inner(i,i)+inner(c,c)-2*inner(i,c)));
      std::swap(ids[i],ids[c]);
    }
    double slope=dot(i)-dot(j);
    double curvature=std::max(1e-14,inner(i,i)+inner(j,j)-2*inner(i,j));
    double step=std::clamp(-slope/curvature,std::max(.1-old,mass[j]-3),
                           std::min(3-old,mass[j]-.1));
    change+=step*(2*slope+step*curvature);
    if(accept(change)) {
      mass[i]+=step;
      mass[j]-=step;
      energy+=change;
    } else std::swap(ids[i],ids[c]);
  }
  void refine(int rounds) {
    for(int r=0;r<rounds;++r) {
      double before=energy;
      for(int i=0;i<k;++i)
        for(int j=0;j<i;++j) move(i,j,i,[](double x){return x<0;});
      if(before-energy<1e-12) break;
    }
  }
};
} // namespace

auto select_panel(const std::vector<Draw>& draws,int bundles,int probes,int first)
    -> std::vector<int> {
  int n=std::ssize(draws);
  auto blocks=kernels(draws,bundles,probes);
  Row gram(n*n);
  constexpr Loss scale{.004,.003,.02,.005,.04};
  for(int i=0;i<n*n;++i)
    for(int a=0;a<5;++a) gram[i]+=blocks[i][a]/scale[a];
  std::mt19937 rng(719103);
  std::vector<int> order(n);
  std::iota(order.begin(),order.end(),0);
  display_weights.clear();
  // Compare complete paths so a good first cache cannot dominate later loads.
  double lowest=1e100;
  std::vector<int> selected;
  for(int path=0;path<6;++path) {
    double total=0;
    Row weights;
    for(int k:{first,2*first,4*first}) {
      int locked=k==first?0:k/2;
      double record=1e100;
      Row best;
      for(int run=0;run<16;++run) {
        Cache p{gram,n,k,order,Row(k,1.)};
        std::shuffle(p.ids.begin()+locked,p.ids.end(),rng);
        p.reset();
        double temp=120;
        for(int iter=0;iter<120000 && k>1;++iter) {
          int i=rng()%k,j=rng()%(k-1);
          if(j>=i) ++j;
          int c=i;
          if(k<n && rng()%2) {
            i=locked+rng()%(k-locked);
            if(i==j) j=(j+1)%k;
            c=k+rng()%(n-k);
          }
          p.move(i,j,c,[&](double x){
            return x<=0 || std::generate_canonical<double,32>(rng)<std::exp(-x/temp);
          });
          temp*=.99992;
        }
        p.refine(160);
        p.reset();
        if(p.energy<record) {
          record=p.energy;
          order=p.ids;
          best=p.mass;
        }
      }
      total+=record/k;
      for(double x:best) weights.push_back(x/k);
    }
    if(total<lowest) {
      lowest=total;
      selected=order;
      display_weights=weights;
    }
  }
  selected.resize(4*first);
  return selected;
}
}
