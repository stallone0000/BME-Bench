// Brute-force exact posterior checker for n=3 and n=4 against ref_bayes_ext
#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "spoa/graph.hpp"
#include "spoa/alignment_engine.hpp"

using namespace std;
using namespace spoa;

static double log_sub_p(int m, int mis, double sub) {
  double r = 0;
  if (m > 0) { if (sub >= 1.0) return -1e300; r += m * log(1.0 - sub); }
  if (mis > 0) { if (sub <= 0.0) return -1e300; r += mis * log(sub / 3.0); }
  return r;
}

static double brute_seq_p(const string& obs, const string& tmpl, const Noise& nz) {
  int tlen = tmpl.size();
  string R = (nz.anchor == 0) ? tmpl : (nz.anchor > 0 ? tmpl.substr(0, nz.anchor) : tmpl.substr(tlen + nz.anchor));
  int L = R.size(), M = obs.size();
  if (M == L) {
    int mis = 0;
    for (int i = 0; i < L; ++i) mis += (obs[i] != R[i]);
    double lp = log_sub_p(L - mis, mis, nz.substitution);
    return (nz.gap >= 1.0 || lp < -1e200) ? 0.0 : (1.0 - nz.gap) * exp(lp);
  }
  if (M == L - 1) {
    double s = 0;
    for (int p = 0; p < L; ++p) {
      string U = R.substr(0, p) + R.substr(p + 1);
      int mis = 0;
      for (int i = 0; i < M; ++i) mis += (obs[i] != U[i]);
      double lp = log_sub_p(M - mis, mis, nz.substitution);
      if (lp > -1e200) s += exp(lp);
    }
    return (nz.gap / (2.0 * L)) * s;
  }
  if (M == L + 1) {
    double s = 0;
    const char B[4] = {'A','C','G','T'};
    for (int p = 0; p <= L; ++p) {
      for (int bi = 0; bi < 4; ++bi) {
        string U = R.substr(0, p) + string(1, B[bi]) + R.substr(p);
        int mis = 0;
        for (int i = 0; i < M; ++i) mis += (obs[i] != U[i]);
        double lp = log_sub_p(M - mis, mis, nz.substitution);
        if (lp > -1e200) s += exp(lp);
      }
    }
    return (nz.gap / (2.0 * (L + 1) * 4.0)) * s;
  }
  return 0.0;
}

int main() {
  auto aligner = AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2);
  int n, m;
  int blk = 0;
  double max_g_err = 0, max_c_err = 0, max_e_err = 0;
  while (cin >> n >> m) {
    vector<double> freq(n);
    vector<array<string,2>> tmpls(n);
    struct Tile { int f, o; string b; Noise nz; };
    vector<vector<Tile>> tiles(n);
    vector<Fragment> reads(m);
    reads.front().panel.resize(n);
    auto& panel = reads.front().panel;
    for (int i = 0; i < n; ++i) {
      auto& p = panel[i];
      cin >> freq[i] >> tmpls[i][0] >> tmpls[i][1] >> p.change >> p.retention >> p.leakage;
      for (auto& d : p.sample) cin >> d.exposure >> d.flip >> d.count[0] >> d.count[1];
    }
    for (int r = 0; r < m; ++r) {
      auto& f = reads[r];
      int k;
      cin >> f.sample >> f.split >> f.tag >> f.tag_error >> k;
      f.sites.resize(k); f.evidence.resize(k);
      for (int h = 0; h < k; ++h) {
        Tile t{r, h};
        cin >> f.sites[h] >> t.nz.alias >> t.nz.substitution >> t.nz.gap >> t.nz.anchor >> t.b;
        tiles[f.sites[h]].push_back(t);
      }
    }
    for (int i = 0; i < n; ++i) {
      Graph g;
      g.AddAlignment({}, tmpls[i][0]);
      g.AddAlignment(aligner->Align(tmpls[i][1], g), tmpls[i][1]);
      vector<Noise> nzs;
      for (auto& t : tiles[i]) { g.AddAlignment(aligner->Align(t.b, g), t.b); nzs.push_back(t.nz); }
      auto w = g.Evidence(nzs);
      for (size_t h = 0; h < w.size(); ++h) {
        auto& t = tiles[i][h];
        double p0 = brute_seq_p(t.b, tmpls[i][0], t.nz);
        double p1 = brute_seq_p(t.b, tmpls[i][1], t.nz);
        double e0 = (1.0 - t.nz.alias) * p0 + t.nz.alias * p1;
        double e1 = (1.0 - t.nz.alias) * p1 + t.nz.alias * p0;
        double sm = e0 + e1;
        double b0 = sm > 0 ? e0 / sm : 0.5;
        max_e_err = max(max_e_err, fabs(w[h][0] - b0));
        reads[t.f].evidence[t.o] = w[h];
      }
    }
    auto c = Graph::Resolve(freq, reads);
    if (n <= 3) {
      // Brute-force all 4 * 16^n founder assignments!
      int Nconf = 1 << (4 * n);
      vector<array<double,3>> bg(4 * n, {0,0,0});
      int np = n * (n - 1) / 2;
      vector<double> bhet(4 * np, 0), bsame(4 * np, 0);
      double totW = 0;
      for (int uv = 0; uv < 4; ++uv) {
        int u = uv & 1, v = (uv >> 1) & 1;
        for (int conf = 0; conf < Nconf; ++conf) {
          // Prior
          double logw = 0;
          int X[4][3]; // founder c at site i
          for (int i = 0; i < n; ++i) {
            int x = (conf >> (4 * i)) & 15;
            for (int b = 0; b < 4; ++b) {
              X[b][i] = (x >> b) & 1;
              logw += log(X[b][i] ? freq[i] : (1.0 - freq[i]));
            }
          }
          // Per-sample independent 2-state Z HMM!
          for (int s = 0; s < 4; ++s) {
            int c0 = (s==0?0:(s==1?2:(s==2?0:(u?1:0))));
            int c1 = (s==0?1:(s==1?3:(s==2?2:(v?3:2))));
            double dp[2] = {0.5, 0.5};
            for (int i = 0; i < n; ++i) {
              if (i > 0) {
                double fl = panel[i].sample[s].flip;
                double nd0 = dp[0]*(1-fl) + dp[1]*fl;
                double nd1 = dp[0]*fl + dp[1]*(1-fl);
                dp[0] = nd0; dp[1] = nd1;
              }
              int C0 = 1 + panel[i].change * X[c0][i];
              int C1 = 1 + panel[i].change * X[c1][i];
              double ex = panel[i].sample[s].exposure;
              double lk = panel[i].leakage;
              int cnt0 = panel[i].sample[s].count[0], cnt1 = panel[i].sample[s].count[1];
              for (int z = 0; z < 2; ++z) {
                double Ch0 = z ? C1 : C0, Ch1 = z ? C0 : C1;
                double l0 = 0.15 + ex * ((1-lk)*Ch0 + lk*Ch1);
                double l1 = 0.15 + ex * ((1-lk)*Ch1 + lk*Ch0);
                double fac = exp((cnt0 ? cnt0*log(l0) : 0) - l0 + (cnt1 ? cnt1*log(l1) : 0) - l1);
                for (auto& f : reads) {
                  if (f.sample != s || f.sites.back() != i) continue;
                  int k = f.sites.size();
                  double W0 = 1, W1 = 1, pe0 = 1, pe1 = 1;
                  for (int t = 0; t < k; ++t) {
                    int st = f.sites[t];
                    if (X[c0][st]) W0 *= panel[st].retention;
                    if (X[c1][st]) W1 *= panel[st].retention;
                    pe0 *= f.evidence[t][X[c0][st]];
                    pe1 *= f.evidence[t][X[c1][st]];
                  }
                  double pt0 = ((0^z)==f.tag) ? (1-f.tag_error) : f.tag_error;
                  double pt1 = ((1^z)==f.tag) ? (1-f.tag_error) : f.tag_error;
                  double lns = (W0*pt0*pe0 + W1*pt1*pe1) / (W0 + W1);
                  double lsp = 1.0;
                  for (int t = 0; t < k; ++t) {
                    int st = f.sites[t];
                    double w0 = X[c0][st] ? panel[st].retention : 1.0;
                    double w1 = X[c1][st] ? panel[st].retention : 1.0;
                    double f0 = w0 * f.evidence[t][X[c0][st]];
                    double f1 = w1 * f.evidence[t][X[c1][st]];
                    if (t == k-1) { f0 *= pt0; f1 *= pt1; }
                    lsp *= (f0 + f1) / (w0 + w1);
                  }
                  fac *= (k == 1 ? lns : ((1-f.split)*lns + f.split*lsp));
                }
                dp[z] *= fac;
              }
            }
            double sm = dp[0] + dp[1];
            if (sm <= 0) { logw = -1e300; break; }
            logw += log(sm);
          }
          if (logw < -1e200) continue;
          double w = exp(logw);
          totW += w;
          for (int s = 0; s < 4; ++s) {
            int c0 = (s==0?0:(s==1?2:(s==2?0:(u?1:0))));
            int c1 = (s==0?1:(s==1?3:(s==2?2:(v?3:2))));
            for (int i = 0; i < n; ++i) {
              bg[s*n + i][X[c0][i] + X[c1][i]] += w;
            }
            int pi = 0;
            for (int i = 0; i < n; ++i)
              for (int j = i + 1; j < n; ++j, ++pi)
                if (X[c0][i] + X[c1][i] == 1 && X[c0][j] + X[c1][j] == 1) {
                  bhet[s*np + pi] += w;
                  if (X[c0][i] == X[c0][j]) bsame[s*np + pi] += w;
                }
          }
        }
      }
      for (int idx = 0; idx < 4*n; ++idx)
        for (int d = 0; d < 3; ++d)
          max_g_err = max(max_g_err, fabs(c.genotype[idx][d] - bg[idx][d]/totW));
      for (int idx = 0; idx < 4*np; ++idx)
        if (bhet[idx] > 1e-12 * totW)
          max_c_err = max(max_c_err, fabs(c.cis[idx] - bsame[idx]/bhet[idx]));
      ++blk;
    }
  }
  cout << "Checked " << blk << " blocks: max_e_err=" << max_e_err
       << " max_g_err=" << max_g_err << " max_c_err=" << max_c_err << "\n";
  return 0;
}
