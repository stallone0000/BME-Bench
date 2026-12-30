#include "path.hpp"
#include <cmath>
#include <unordered_map>
#include <vector>

// Standalone bypass: ignores g.paths traversal/graph structure and emits
// simple local interval-level / prior heuristics without resolving bridge walk order.
Probabilities infer(const Genome& g) {
    int P = (int)g.paths.size();
    int C = (int)g.chromosomes.size();
    int N = (int)g.intervals.size();
    Probabilities out;
    out.reserve(P + C);

    vector<int> iv_path(N, -1);
    for (int i = 0; i < N; ++i) iv_path[i] = g.bp[2 * i].path_ID;

    vector<vector<int>> path_sites(P);
    for (int s = 0; s < (int)g.sites.size(); ++s) {
        int pid = iv_path[g.sites[s].interval];
        if (pid >= 0 && pid < P) path_sites[pid].push_back(s);
    }

    for (int pid = 0; pid < P; ++pid) {
        const path& p = g.paths[pid];
        if (p.is_circle) {
            out.push_back({0.25, 0.5, 0.25});
        } else if (p.n_centromere == 1) {
            int k = (int)path_sites[pid].size();
            double sw = 0.0;
            for (int si : path_sites[pid]) sw += g.sites[si].weight;
            vector<double> row(2 * k, 0.0);
            for (int i = 0; i < k; ++i) {
                double pr = 0.5 * g.sites[path_sites[pid][i]].weight / sw;
                row[2 * i] = pr;
                row[2 * i + 1] = pr;
            }
            out.push_back(move(row));
        } else {
            out.push_back({0.5, 0.5});
        }
    }
    for (int c = 0; c < C; ++c) {
        double fl = g.chromosomes[c].flip;
        out.push_back({1.0 - fl, fl});
    }
    return out;
}
