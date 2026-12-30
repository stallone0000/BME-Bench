#include "spoa/graph.hpp"
#include "spoa/alignment_engine.hpp"
#include <iomanip>
#include <cmath>
using namespace std;
using namespace spoa;

struct Tile {
  int fragment, offset;
  string bases;
  Noise error;
};

int main() {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cout << setprecision(12);
  auto aligner = AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2);
  int n,m;
  while (cin >> n >> m) {
    vector<double> freq(n);
    vector<array<string,2>> templates(n);
    vector<vector<Tile>> tiles(n);
    vector<Fragment> reads(m);
    auto& panel=reads.front().panel;
    panel.resize(n);
    for(int i=0;i<n;++i) {
      auto& p=panel[i];
      cin >> freq[i] >> templates[i][0] >> templates[i][1]
          >> p.change >> p.retention >> p.leakage;
      for(auto& d:p.sample)
        cin >> d.exposure >> d.flip >> d.count[0] >> d.count[1];
      for(auto& v:p.earlier) cin >> v[0] >> v[1];
    }
    for(int r=0;r<m;++r) {
      auto& f=reads[r];
      int k;
      cin >> f.sample >> f.visit >> f.split >> f.tag >> f.tag_error >> k;
      f.sites.resize(k);
      f.evidence.resize(k);
      for(int h=0;h<k;++h) {
        int& site=f.sites[h];
        Tile t{r,h};
        cin >> site >> t.error.alias >> t.error.substitution >> t.error.gap >> t.error.anchor >> t.bases;
        tiles[site].push_back(t);
      }
    }
    for(int i=0;i<n;++i) {
      Graph graph;
      graph.AddAlignment({},templates[i][0]);
      graph.AddAlignment(aligner->Align(templates[i][1],graph),templates[i][1]);
      vector<Noise> errors;
      for(auto& t:tiles[i]) {
        graph.AddAlignment(aligner->Align(t.bases,graph),t.bases);
        errors.push_back(t.error);
      }
      auto weights=graph.Evidence(errors);
      if(weights.size()!=errors.size()) return 2;
      for(size_t h=0;h<weights.size();++h) {
        auto w=weights[h];
        if(!(w[0]>=0 && w[1]>=0 && abs(w[0]+w[1]-1)<1e-7)) return 3;
        auto& t=tiles[i][h];
        reads[t.fragment].evidence[t.offset]=w;
      }
    }
    auto c=Graph::Resolve(freq,reads);
    if(c.genotype.size()!=size_t(4*n) || c.cis.size()!=size_t(2*n*(n-1))) return 4;
    for(auto& s:c.paths) cout << s << ' ';
    cout << c.paternal << ' ' << c.maternal;
    for(auto& g:c.genotype) for(double x:g) cout << ' ' << x;
    for(double x:c.cis) cout << ' ' << x;
    for(int i=0;i<n;i++) for(double x:c.mosaic[i]) cout << ' ' << x;
    cout << '\n';
  }
}
