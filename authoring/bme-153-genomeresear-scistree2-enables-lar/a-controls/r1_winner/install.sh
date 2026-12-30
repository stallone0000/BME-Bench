#!/bin/bash
set -eu
cd /workspace
# step 9
cat > src/Search.hpp <<'EOF'
#ifndef CLT_SEARCH_HPP
#define CLT_SEARCH_HPP

#include <array>
#include <string>
#include <vector>

struct Matrix {
    int cells = 0, sites = 0;
    double baseline = 0;
    std::vector<std::string> names;
    std::vector<double> odds;
    explicit Matrix(const std::string &path);
};

struct Tree {
    int leaves, root, next;
    std::vector<std::array<int, 2>> children;
    std::vector<int> parent, order;
    explicit Tree(int n);
    int join(int a, int b);
    void refresh();
    void prune(int node);
    void graft(int node, int target, int junction);
    void reroot(int subtree, int edge);
    std::string print(int node, const std::vector<std::string> &names) const;
};

Tree read_tree(int n, const std::string &path);
Tree neighbor_join(const Matrix &input, bool soft);
Tree search(Tree tree, const Matrix &input, bool spr, bool reroot, int iterations, int threads);
double certify(const Tree &tree, const Matrix &input, const std::string &path);

#endif
EOF
cat > src/main.cpp <<'EOF'
#include "Search.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

int main(int argc, char **argv) {
    try {
        bool verbose = false, nj = false, spr = true, reroot = false;
        int iterations = 1000, threads = 1;
        std::string path, initial;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-v") verbose = true;
            else if (arg == "-n") nj = true;
            else if (arg == "-r") spr = true;
            else if (arg == "-q") spr = false;
            else if (arg == "-u") reroot = true;
            else if (arg == "-s" || arg == "-T" || arg == "-i") {
                if (++i == argc) throw std::runtime_error("Missing value for " + arg);
                if (arg == "-i") initial = argv[i];
                else if (arg == "-s") iterations = std::stoi(argv[i]);
                else threads = std::stoi(argv[i]);
            } else if (path.empty() && arg.front() != '-') path = arg;
            else throw std::runtime_error("Unexpected argument " + arg);
        }
        if (path.empty() || iterations < 1 || threads < 1)
            throw std::runtime_error("Usage: clt_engine [-v] [-n|-q|-r] [-u] [-s iterations] [-T threads] [-i tree] input");
        const Matrix data(path);
        Tree tree = initial.empty() || nj ? neighbor_join(data, true) : read_tree(data.cells, initial);
        if (nj) {
            if (verbose) std::cout << "Initial tree from noisy genotypes: " << tree.print(tree.root, data.names) << ";\n";
            return 0;
        }
        if (initial.empty()) {
            Tree alternative = neighbor_join(data, false);
            if (certify(alternative, data, "") > certify(tree, data, ""))
                tree = std::move(alternative);
        }
        tree = search(std::move(tree), data, spr, reroot, iterations, threads);
        const double likelihood = certify(tree, data, verbose ? path + ".genos.imp" : "");
        if (verbose) {
            std::cout << std::setprecision(16) << "Maximum log-likelihood: " << likelihood << '\n'
                      << "Constructed single cell phylogeny: " << tree.print(tree.root, data.names) << ";\n";
        }
    } catch (const std::exception &error) {
        std::cerr << "clt_engine: " << error.what() << '\n';
        return 1;
    }
}
EOF
cat > src/Search.cpp <<'EOF'
#include "Search.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

Matrix::Matrix(const std::string &path) {
    std::ifstream file(path);
    std::string line, key, name;
    if (!std::getline(file, line)) throw std::runtime_error("Cannot read " + path);
    std::istringstream header(line);
    int expected = 0;
    header >> key;
    if (key != "HAPLOID") throw std::runtime_error("Expected HAPLOID header");
    if (header >> expected >> cells) {
        while (header >> name) names.push_back(name);
        if (static_cast<int>(names.size()) != cells) throw std::runtime_error("Invalid cell names");
    }

    std::vector<double> rows;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        const auto start = rows.size();
        double p;
        while (row >> p) {
            p = std::clamp(p, 1e-5, 1.0 - 1e-5);
            baseline += std::log(p);
            rows.push_back(std::log1p(-p) - std::log(p));
        }
        const int count = rows.size() - start;
        if (!count) continue;
        if (!cells) cells = count;
        if (count != cells) throw std::runtime_error("Probability rows have different lengths");
        ++sites;
    }
    if (cells < 1 || sites < 1 || (expected && sites != expected))
        throw std::runtime_error("Invalid matrix dimensions");
    if (names.empty()) {
        for (int i = 0; i < cells; ++i) names.push_back(std::to_string(i + 1));
    }

    odds.resize(rows.size());
    for (int s = 0; s < sites; ++s)
        for (int i = 0; i < cells; ++i)
            odds[i * sites + s] = rows[s * cells + i];
}

Tree::Tree(int n)
    : leaves(n), root(0), next(n), children(2 * n - 1, {-1, -1}), parent(2 * n - 1, -1) {}

int Tree::join(int a, int b) {
    if (next >= static_cast<int>(children.size())) throw std::runtime_error("Too many internal nodes");
    children[next] = {a, b};
    return next++;
}

void Tree::refresh() {
    order.clear();
    order.push_back(root);
    parent[root] = -1;
    for (size_t i = 0; i < order.size(); ++i) {
        const int v = order[i];
        if (v < leaves) continue;
        for (const int u : children[v]) {
            parent[u] = v;
            order.push_back(u);
        }
    }
}

void Tree::prune(int node) {
    const int junction = parent[node];
    const int sibling = children[junction][children[junction][0] == node];
    const int ancestor = parent[junction];
    if (ancestor < 0) root = sibling;
    else children[ancestor][children[ancestor][1] == junction] = sibling;
    parent[sibling] = ancestor;
}

void Tree::graft(int node, int target, int junction) {
    const int ancestor = parent[target];
    if (ancestor < 0) root = junction;
    else children[ancestor][children[ancestor][1] == target] = junction;
    children[junction] = {node, target};
    refresh();
}

void Tree::reroot(int subtree, int edge) {
    // Suppress the old subtree root, then reuse it to split the selected edge.
    int v = edge, above = parent[v];
    const int left = v;
    const int right = above;
    while (parent[above] != subtree) {
        const int next_above = parent[above];
        children[above][children[above][1] == v] = next_above;
        v = above;
        above = next_above;
    }
    const int sibling = children[subtree][children[subtree][0] == above];
    children[above][children[above][1] == v] = sibling;
    children[subtree] = {left, right};
    refresh();
}

std::string Tree::print(int node, const std::vector<std::string> &names) const {
    if (node < leaves) return names[node];
    const auto [a, b] = children[node];
    return "(" + print(a, names) + "," + print(b, names) + ")";
}

Tree read_tree(int n, const std::string &path) {
    std::ifstream file(path);
    const std::string nwk((std::istreambuf_iterator<char>(file)), {});
    Tree tree(n);
    std::vector<bool> seen(n);
    size_t pos = 0;
    const auto skip = [&]() {
        while (pos < nwk.size() && std::isspace(static_cast<unsigned char>(nwk[pos]))) ++pos;
    };
    const auto eat = [&](char c) {
        skip();
        if (pos >= nwk.size() || nwk[pos++] != c) throw std::runtime_error("Invalid binary Newick");
    };
    const std::function<int()> parse = [&]() -> int {
        skip();
        int node;
        if (pos < nwk.size() && nwk[pos] == '(') {
            ++pos;
            const int a = parse();
            eat(',');
            const int b = parse();
            eat(')');
            node = tree.join(a, b);
        } else {
            size_t len = 0;
            node = std::stoi(nwk.substr(pos), &len) - 1;
            if (node < 0 || node >= n || seen[node]) throw std::runtime_error("Invalid warm-start leaf index");
            seen[node] = true;
            pos += len;
        }
        while (pos < nwk.size() && std::string(",);").find(nwk[pos]) == std::string::npos) ++pos;
        return node;
    };
    tree.root = parse();
    if (std::find(seen.begin(), seen.end(), false) != seen.end()) throw std::runtime_error("Missing warm-start leaf");
    tree.refresh();
    return tree;
}

Tree neighbor_join(const Matrix &input, bool soft) {
    const int n = input.cells, m = input.sites;
    Tree tree(n);
    if (n == 1) {
        tree.refresh();
        return tree;
    }
    // An additional all-reference taxon gives a rooted tree after NJ.
    const int outgroup = n;
    const int stride = n + 1;
    std::vector<double> d(stride * stride), state(n * m), weight(n * m);
    for (int k = 0; k < n * m; ++k) {
        const double q = input.odds[k];
        state[k] = soft ? std::tanh(q * 0.5) : ((q > 0) - (q < 0));
        weight[k] = std::abs(state[k]);
    }
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b <= n; ++b) {
            double diff = 0, overlap = 0;
            for (int s = 0; s < m; ++s) {
                const double qa = state[a * m + s], wa = weight[a * m + s];
                const double qb = b == n ? -1 : state[b * m + s];
                const double wb = b == n ? 1 : weight[b * m + s];
                diff += wa * wb - qa * qb;
                overlap += wa * wb;
            }
            d[a * stride + b] = d[b * stride + a] = overlap > 0 ? 0.5 * diff / overlap : 0.5;
        }
    }

    std::vector<int> active(stride), mapped(stride);
    std::iota(active.begin(), active.end(), 0);
    mapped = active;
    std::vector<double> sums(stride);
    // Build the unrooted NJ graph first, then orient away from the outgroup.
    std::vector<std::vector<int>> edges(2 * stride - 2);
    int next = stride;
    const auto link = [&](int a, int b) {
        edges[a].push_back(b);
        edges[b].push_back(a);
    };
    while (active.size() > 2) {
        const int count = active.size();
        for (int a : active) {
            sums[a] = 0;
            for (int b : active) sums[a] += d[a * stride + b];
        }
        int a = 0, b = 0;
        double best = std::numeric_limits<double>::infinity();
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                const int u = active[i], v = active[j];
                const double score = (count - 2) * d[u * stride + v] - sums[u] - sums[v];
                if (score < best) {
                    best = score;
                    a = u;
                    b = v;
                }
            }
        }
        link(next, mapped[a]);
        link(next, mapped[b]);
        mapped[a] = next++;
        for (int u : active) {
            if (u == a || u == b) continue;
            d[a * stride + u] = d[u * stride + a] =
                0.5 * (d[a * stride + u] + d[b * stride + u] - d[a * stride + b]);
        }
        active.erase(std::find(active.begin(), active.end(), b));
    }
    link(mapped[active[0]], mapped[active[1]]);
    const std::function<int(int, int)> orient = [&](int v, int p) -> int {
        if (v < n) return v;
        int child[2], index = 0;
        for (int u : edges[v]) if (u != p) child[index++] = orient(u, v);
        return tree.join(child[0], child[1]);
    };
    tree.root = orient(edges[outgroup][0], outgroup);
    tree.refresh();
    return tree;
}

double certify(const Tree &tree, const Matrix &input, const std::string &path) {
    const int m = input.sites, n = input.cells;
    std::vector<double> q(tree.children.size());
    std::ofstream output;
    if (!path.empty()) {
        output.open(path);
        if (!output) throw std::runtime_error("Cannot write " + path);
    }
    double score = input.baseline;
    for (int s = 0; s < m; ++s) {
        int winner = -1;
        double best = 0;
        for (auto it = tree.order.rbegin(); it != tree.order.rend(); ++it) {
            const int v = *it;
            if (v < n) q[v] = input.odds[v * m + s];
            else {
                const auto [a, b] = tree.children[v];
                q[v] = q[a] + q[b];
            }
            if (q[v] > best) {
                best = q[v];
                winner = v;
            }
        }
        score += best;
        if (output) {
            std::vector<int> genotype(n);
            const auto mark = [&](const auto &self, int v) -> void {
                if (v < n) genotype[v] = 1;
                else for (int child : tree.children[v]) self(self, child);
            };
            if (winner >= 0) mark(mark, winner);
            output << "Site " << s + 1 << '\t';
            for (int i = 0; i < n; ++i) output << (i ? " " : "") << genotype[i];
            output << '\n';
        }
    }
    return score;
}
EOF
cat > src/Makefile <<'EOF'
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
THREAD_FLAGS = -fopenmp

all: clt_engine

main.o Search.o: Search.hpp

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(THREAD_FLAGS) -c $< -o $@

clt_engine: main.o Search.o
	$(CXX) $(CXXFLAGS) $(THREAD_FLAGS) $^ -o $@

clean:
	rm -f *.o clt_engine

.PHONY: all clean
EOF
# step 10
cat >> src/Search.cpp <<'EOF'

namespace {

struct SiteTable {
    int width;
    std::vector<float> data;
    SiteTable(int nodes, int sites) : width(sites), data(nodes * sites) {}
    float *operator[](int node) { return data.data() + node * width; }
    const float *operator[](int node) const { return data.data() + node * width; }
};

struct Move {
    int source = -1, target = -1;
    double gain = 0;
};

class Scorer {
    const int sites;
    SiteTable q, inside, outside;
    std::vector<float> current;

public:
    explicit Scorer(const Matrix &input)
        : sites(input.sites), q(2 * input.cells - 1, sites),
          inside(2 * input.cells - 1, sites), outside(2 * input.cells - 1, sites),
          current(sites) {
        for (int v = 0; v < input.cells; ++v)
            std::copy_n(input.odds.data() + v * sites, sites, q[v]);
    }

    void refresh(const Tree &tree) {
        for (auto it = tree.order.rbegin(); it != tree.order.rend(); ++it) {
            const int v = *it;
            if (v < tree.leaves) {
                std::copy_n(q[v], sites, inside[v]);
                continue;
            }
            const auto [a, b] = tree.children[v];
            for (int s = 0; s < sites; ++s) {
                q[v][s] = q[a][s] + q[b][s];
                inside[v][s] = std::max({q[v][s], inside[a][s], inside[b][s]});
            }
        }
        std::fill_n(outside[tree.root], sites, 0);
        for (int s = 0; s < sites; ++s) current[s] = std::max(0.0f, inside[tree.root][s]);
        for (int v : tree.order) {
            if (v < tree.leaves) continue;
            const auto [a, b] = tree.children[v];
            for (int s = 0; s < sites; ++s) {
                const float upper = std::max(outside[v][s], q[v][s]);
                outside[a][s] = std::max(upper, inside[b][s]);
                outside[b][s] = std::max(upper, inside[a][s]);
            }
        }
    }

    Move nni(const Tree &tree, int v) const {
        if (v < tree.leaves || v == tree.root) return {};
        const int p = tree.parent[v];
        const int sibling = tree.children[p][tree.children[p][0] == v];
        const auto [a, b] = tree.children[v];
        float gain_a = 0, gain_b = 0;
        for (int s = 0; s < sites; ++s) {
            const float fixed = std::max({outside[v][s], inside[a][s], inside[b][s]});
            gain_a += std::max(fixed, q[a][s] + q[sibling][s]) - current[s];
            gain_b += std::max(fixed, q[b][s] + q[sibling][s]) - current[s];
        }
        return gain_a > gain_b ? Move{sibling, a, gain_a} : Move{sibling, b, gain_b};
    }

    Move spr(const Tree &tree, int cut) const {
        if (cut == tree.root) return {};

        Tree rest = tree;
        const int junction = rest.parent[cut];
        const int sibling = rest.children[junction][rest.children[junction][0] == cut];
        rest.prune(cut);
        rest.refresh();

        const int nodes = tree.children.size();
        // Only strict ancestors of the removed junction change on the pruned tree.
        SiteTable changed_q(nodes, sites), changed_in(nodes, sites);
        std::vector<const float *> sums(nodes), within(nodes);
        for (int v : rest.order) {
            sums[v] = q[v];
            within[v] = inside[v];
        }
        for (int v = rest.parent[sibling]; v >= 0; v = rest.parent[v]) {
            const auto [a, b] = rest.children[v];
            auto *sum = changed_q[v];
            auto *maximum = changed_in[v];
            for (int s = 0; s < sites; ++s) {
                sum[s] = sums[a][s] + sums[b][s];
                maximum[s] = std::max({sum[s], within[a][s], within[b][s]});
            }
            sums[v] = sum;
            within[v] = maximum;
        }

        // For an insertion above v, all strict ancestors gain q[cut]. Other
        // candidates are unchanged clades in v, cut, and the off-path siblings.
        SiteTable off_path(nodes, sites), upward(nodes, sites);
        const float *cut_sum = q[cut], *cut_inside = inside[cut];
        for (int s = 0; s < sites; ++s) {
            off_path[rest.root][s] = std::max(0.0f, cut_inside[s]);
            upward[rest.root][s] = -std::numeric_limits<float>::infinity();
        }
        Move best;
        for (int v : rest.order) {
            auto *off = off_path[v];
            auto *up = upward[v];
            float gain = 0;
            if (v < tree.leaves) {
                for (int s = 0; s < sites; ++s) {
                    const float best_at_site = std::max({off[s], up[s], within[v][s], sums[v][s] + cut_sum[s]});
                    gain += best_at_site - current[s];
                }
            } else {
                const auto [a, b] = rest.children[v];
                for (int s = 0; s < sites; ++s) {
                    const float inserted = std::max(up[s], sums[v][s] + cut_sum[s]);
                    const float best_at_site = std::max({off[s], inserted, within[v][s]});
                    gain += best_at_site - current[s];
                    off_path[a][s] = std::max(off[s], within[b][s]);
                    off_path[b][s] = std::max(off[s], within[a][s]);
                    upward[a][s] = inserted;
                    upward[b][s] = inserted;
                }
            }
            if (v != sibling && gain > best.gain) best = {cut, v, gain};
        }
        return best;
    }

    Move reroot(const Tree &tree, int subtree) const {
        if (subtree < tree.leaves) return {};
        Move best;
        const auto [left, right] = tree.children[subtree];
        const auto visit = [&](const auto &self, int v, const std::vector<float> &off) -> void {
            std::vector<float> upper(sites);
            float gain = 0;
            for (int s = 0; s < sites; ++s) {
                upper[s] = std::max(off[s], q[subtree][s] - q[v][s]);
                gain += std::max(upper[s], inside[v][s]) - current[s];
            }
            if (gain > best.gain) best = {subtree, v, gain};
            if (v < tree.leaves) return;
            const auto [a, b] = tree.children[v];
            std::vector<float> next(sites);
            for (int s = 0; s < sites; ++s) next[s] = std::max(upper[s], inside[b][s]);
            self(self, a, next);
            for (int s = 0; s < sites; ++s) next[s] = std::max(upper[s], inside[a][s]);
            self(self, b, next);
        };
        for (int child : {left, right}) {
            if (child < tree.leaves) continue;
            const int sibling = child == left ? right : left;
            const auto [a, b] = tree.children[child];
            std::vector<float> off(sites);
            for (int s = 0; s < sites; ++s)
                off[s] = std::max({outside[subtree][s], q[subtree][s], inside[sibling][s], inside[b][s]});
            visit(visit, a, off);
            for (int s = 0; s < sites; ++s)
                off[s] = std::max({outside[subtree][s], q[subtree][s], inside[sibling][s], inside[a][s]});
            visit(visit, b, off);
        }
        return best;
    }
};

}  // namespace

Tree search(Tree tree, const Matrix &input, bool spr, bool reroot, int iterations, int threads) {
    Scorer scorer(input);
    scorer.refresh(tree);
    const int nodes = tree.children.size();
    std::vector<Move> moves(nodes);
    int accepted = 0;

    const auto graft = [&](Move move) {
        const int junction = tree.parent[move.source];
        tree.prune(move.source);
        tree.graft(move.source, move.target, junction);
        scorer.refresh(tree);
        ++accepted;
    };

    // Cheap NNI sweeps remove most local error before evaluating distant grafts.
    const auto nni_sweep = [&]() {
        const int start = accepted;
        for (int v = tree.leaves; v < nodes && accepted < iterations; ++v) {
            const Move move = scorer.nni(tree, v);
            if (move.gain > 0.002) graft(move);
        }
        return accepted > start;
    };

    if (reroot && accepted < iterations) {
        const Move move = scorer.reroot(tree, tree.root);
        if (move.gain > 0.002) {
            tree.reroot(move.source, move.target);
            scorer.refresh(tree);
            ++accepted;
        }
    }

    for (int pass = 0; pass < 6 && accepted < iterations && nni_sweep(); ++pass) {}
    if (!spr && !reroot) {
        while (accepted < iterations && nni_sweep()) {}
        return tree;
    }
    // Use more full neighborhoods on small inputs. Large passes have quadratic
    // work, and a final NNI sweep can finish the local cleanup cheaply.
    const int passes = tree.leaves < 100 ? 16 : (tree.leaves < 210 ? 8 : 5);
    for (int pass = 0; pass < passes && accepted < iterations; ++pass) {
        const int start = accepted;
        if (spr) {
            const int batch = std::min(threads, nodes);
            for (int v = 0; v < nodes && accepted < iterations; v += batch) {
                const int end = std::min(v + batch, nodes);
                #pragma omp parallel for num_threads(batch) if(batch > 1)
                for (int u = v; u < end; ++u) moves[u] = scorer.spr(tree, u);
                Move best;
                for (int u = v; u < end; ++u) if (moves[u].gain > best.gain) best = moves[u];
                if (best.gain > 0.002) graft(best);
            }
        }
        if (reroot && accepted < iterations) {
            #pragma omp parallel for num_threads(threads) if(threads > 1) schedule(dynamic, 4)
            for (int v = tree.leaves; v < nodes; ++v) moves[v] = scorer.reroot(tree, v);
            Move best;
            for (int v = tree.leaves; v < nodes; ++v) if (moves[v].gain > best.gain) best = moves[v];
            if (best.gain > 0.002) {
                tree.reroot(best.source, best.target);
                scorer.refresh(tree);
                ++accepted;
            }
        }
        if (accepted == start) break;
        nni_sweep();
    }
    while (accepted < iterations && nni_sweep()) {}
    return tree;
}
EOF
# step 14
cat > clt_infer/read_model.py <<'EOF'
"""Count likelihoods with endpoint dropout and continuous amplification imbalance."""
from math import comb

import numpy as np
from scipy.special import betainc, expit, logsumexp


# Angular spacing resolves both ends of low-concentration beta distributions.
ANGLES = np.linspace(0, np.pi, 41)
EDGES = (1 - np.cos(ANGLES)) / 2
NODES = (1 - np.cos((ANGLES[1:] + ANGLES[:-1]) / 2)) / 2


class ReadModel:
    def __init__(self, ref, alt):
        self.ref = np.asarray(ref, dtype=float)
        self.alt = np.asarray(alt, dtype=float)
        self.depth = self.ref + self.alt
        self.covered = self.depth > 0
        self.dropout = np.full(ref.shape[1], 0.36)
        self.balance = np.full(ref.shape[1], 0.49)
        self.concentration = np.full(ref.shape[1], 2.2)
        self.error = self.estimate_errors()

    def binomial(self, p):
        return self.alt * np.log(p) + self.ref * np.log1p(-p)

    def amplification(self, error, balance, concentration, moments=False, weights=None):
        cumulative = betainc(balance * concentration, (1 - balance) * concentration,
                             EDGES[:, None])
        masses = np.maximum(np.diff(cumulative, axis=0), 1e-300)
        logs = np.log(masses)
        result = np.full(self.depth.shape, -np.inf)
        if moments:
            pieces = []
        for node, logmass in zip(NODES, logs):
            prob = error + (1 - 2 * error) * node
            term = self.binomial(prob) + logmass
            result = np.logaddexp(result, term)
            if moments:
                pieces.append(term)
        if moments:
            conditional = [np.sum(np.exp(term - result) * weights, axis=0) for term in pieces]
            return result, np.asarray(conditional)
        return result

    def likelihoods(self):
        wild = self.binomial(self.error)
        hom = self.binomial(1 - self.error)
        middle = self.amplification(self.error, self.balance, self.concentration)
        het = np.logaddexp(np.log(self.dropout / 2) + np.logaddexp(wild, hom),
                           np.log1p(-self.dropout) + middle)
        return wild, hom, middle, het

    def estimate_errors(self):
        m = self.depth.shape[0]
        scores = np.full(m, -np.inf)
        estimates = np.full(m, 0.006)
        for error in (0.0008, 0.002, 0.0045, 0.008, 0.013, 0.021, 0.033, 0.05,
                      0.074, 0.10, 0.13, 0.16, 0.195, 0.23, 0.265):
            wild = self.binomial(error)
            hom = self.binomial(1 - error)
            middle = self.amplification(error, np.array([0.48]), np.array([2.2]))
            het = np.logaddexp(np.log(0.18) + np.logaddexp(wild, hom), np.log(0.64) + middle)
            odds = het - wild
            fraction = np.full((m, 1), 0.14)
            for _ in range(16):
                called = expit(odds + np.log(fraction / (1 - fraction))) * self.covered
                fraction = (called.sum(axis=1, keepdims=True) + 0.08) / (
                    self.covered.sum(axis=1, keepdims=True) + 1.4)
            score = (wild + np.logaddexp(np.log1p(-fraction), np.log(fraction) + odds)).sum(axis=1)
            score -= 9 * error
            improve = score > scores
            scores[improve] = score[improve]
            estimates[improve] = error
        return estimates[:, None]

    def calibrate(self, genotypes, keep, rounds=2):
        """Estimate amplification parameters from covered marker calls."""
        het_mask = genotypes * self.covered * keep[None, :]
        nonmutant = (1 - genotypes) * self.covered * keep[None, :]
        for _ in range(rounds):
            wild, hom, middle, het = self.likelihoods()
            middle_weight = np.exp(np.log1p(-self.dropout) + middle - het) * het_mask
            nhet = het_mask.sum(axis=0)
            self.dropout = np.clip((nhet - middle_weight.sum(axis=0) + 5 * 0.36) /
                                   (nhet + 5), 0.04, 0.86)
            _, mass = self.amplification(self.error, self.balance, self.concentration,
                                         moments=True, weights=middle_weight)
            effective = mass.sum(axis=0)
            prior = 8
            mean = (NODES @ mass + prior * 0.48) / (effective + prior)
            square = (NODES**2 @ mass + prior * (0.48**2 + 0.48 * 0.52 / 3.2)) / (effective + prior)
            self.balance = np.clip(mean, 0.19, 0.65)
            self.concentration = np.clip(mean * (1 - mean) / np.maximum(square - mean**2, 0.002) - 1,
                                         0.65, 25)

            # Suppress residual mutant contamination when refining error on
            # wild-type calls. This also limits leverage from deep outliers.
            weight = nonmutant * expit(5 - (het - wild))
            alt = (self.alt * weight).sum(axis=1, keepdims=True)
            depth = (self.depth * weight).sum(axis=1, keepdims=True)
            updated = (alt + 50 * self.error) / (depth + 50)
            self.error = np.clip(updated, np.maximum(0.00035, 0.53 * self.error),
                                 np.minimum(0.29, 1.7 * self.error))

    def odds(self):
        wild, _, _, het = self.likelihoods()
        return np.where(self.covered, het - wild, 0.0)

    def doublet_odds(self):
        """Likelihood ratios for one or two alternate copies among four."""
        wild = self.binomial(self.error)
        hom = self.binomial(1 - self.error)
        qdrop = np.minimum(0.45, self.dropout / 2)
        components = {0: wild, 1: hom}
        for dosage in (0.25, 1 / 3, 0.5, 2 / 3, 0.75):
            # A common relative amplification bias acts on allele dosage.
            shifted = dosage * self.balance / (
                dosage * self.balance + (1 - dosage) * (1 - self.balance))
            components[dosage] = self.amplification(self.error, shifted, self.concentration)
        output = []
        for copies in (1, 2):
            weights = {}
            for a in range(copies + 1):
                for b in range(5 - copies):
                    if a + b:
                        fraction = a / (a + b)
                        weights[fraction] = weights.get(fraction, 0) + (
                            comb(copies, a) * comb(4 - copies, b) *
                            (1 - qdrop)**(a + b) * qdrop**(4 - a - b) / (1 - qdrop**4))
            ll = logsumexp([components[q] + np.log(weight) for q, weight in weights.items()], axis=0)
            output.append(np.where(self.covered, ll - wild, 0.0))
        return output
EOF
# step 18
cat > clt_infer/reconstruct.py <<'EOF'
"""Fit a clonal tree and separate single-cell profiles from droplet mixtures."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from .read_model import ReadModel


ENGINE = Path(__file__).resolve().parent.parent / "src" / "clt_engine"


def fit_tree(odds, threads, warm=None):
    """Use local leaf indices in the native search and its warm start."""
    with TemporaryDirectory(prefix="clt-") as directory:
        path = Path(directory) / "matrix.txt"
        np.savetxt(path, expit(-odds), fmt="%.9g", header="HAPLOID", comments="")
        args = [str(ENGINE), "-v", "-r", "-u", "-T", str(threads)]
        if warm:
            initial = Path(directory) / "initial.nwk"
            initial.write_text(warm + ";\n", encoding="utf-8")
            args.extend(("-i", str(initial)))
        proc = subprocess.run([*args, str(path)], text=True, capture_output=True, check=True)
    prefix = "Constructed single cell phylogeny: "
    return next(line.removeprefix(prefix) for line in proc.stdout.splitlines()
                if line.startswith(prefix)).rstrip(";")


def topology(newick):
    """Parse the native engine's unadorned binary tree over numeric indices."""
    stack = [[]]
    leaves = []
    integers = ""
    for ch in newick + ";":
        if ch.isdigit():
            integers += ch
            continue
        if integers:
            leaf = int(integers) - 1
            stack[-1].append(leaf)
            leaves.append(leaf)
            integers = ""
        if ch == "(":
            stack.append([])
        elif ch == ")":
            stack[-2].append(tuple(stack.pop()))
    return stack[0][0], len(leaves)


def format_tree(tree, names):
    if isinstance(tree, int):
        return str(names[tree])
    a, b = tree
    return "(" + format_tree(a, names) + "," + format_tree(b, names) + ")"


def restrict_tree(tree, index):
    if isinstance(tree, int):
        return index.get(tree)
    a, b = (restrict_tree(child, index) for child in tree)
    if a is None:
        return b
    if b is None:
        return a
    return a, b


def clades_and_lca(tree, n):
    membership = []
    lca = np.zeros((n, n), dtype=int)

    def visit(node):
        if isinstance(node, int):
            tips = [node]
            lca[node, node] = len(membership)
        else:
            left, right = map(visit, node)
            lca[np.ix_(left, right)] = lca[np.ix_(right, left)] = len(membership)
            tips = left + right
        mask = np.zeros(n)
        mask[tips] = 1
        membership.append(mask)
        return tips

    visit(tree)
    return np.asarray(membership), lca


def place_mutations(odds, branches, error):
    # Partial coverage is neutral. A modest site-level null prior suppresses
    # isolated artifacts while allowing strongly supported private mutations.
    evidence = np.clip(odds, -6, 16) @ branches.T
    size = branches.sum(axis=1)
    penalty = np.where(size == 1, 2.8, 2.0) + 13 * error
    scores = evidence - penalty
    winner = scores.argmax(axis=1)
    supported = scores[np.arange(len(winner)), winner] > 0
    calls = (branches[winner] * supported[:, None]).astype(np.int8)
    return calls, np.where(supported, winner, -1)


def decompose(g, branches, lca, placement, singlet_odds, doublet_odds, parents, queries):
    """Score all possible parent pairs using dosage at their shared ancestor."""
    dosage1, dosage2 = (np.clip(x, -7, 22) for x in doublet_odds)
    singlet_odds = np.clip(singlet_odds, -7, 22)
    columns = g.astype(float)
    pairs = np.triu_indices(len(parents), 1)
    shared_node = lca[pairs]
    tree_genotypes = np.zeros((len(g), len(branches)))
    supported = placement >= 0
    # A marker is in an ancestral profile exactly when its clade contains
    # the full descendant set of that ancestor.
    sizes = branches.sum(axis=1)
    tree_genotypes[supported] = (
        branches[placement[supported]] @ branches.T >= sizes[None, :] - 0.5)
    part = columns.T @ dosage1
    overlap = tree_genotypes.T @ (dosage2 - 2 * dosage1)
    single = columns.T @ singlet_odds
    index = {cell: i for i, cell in enumerate(parents)}
    result = {}
    for cell in queries:
        score = part[pairs[0], cell] + part[pairs[1], cell] + overlap[shared_node, cell]
        own = index.get(cell)
        if own is not None:
            score[(pairs[0] == own) | (pairs[1] == own)] = -np.inf
        if len(score) == 0 or not np.isfinite(score).any():
            continue
        best_single = single[:, cell].max()
        ranked = np.argsort(-score, kind="stable")
        for choice in ranked[: min(100, len(ranked))]:
            a, b = pairs[0][choice], pairs[1][choice]
            if not np.isfinite(score[choice]):
                break
            gain = score[choice] - best_single
            if gain < 7:
                break
            unique_a = (g[:, a] == 1) & (g[:, b] == 0)
            unique_b = (g[:, b] == 1) & (g[:, a] == 0)
            ea, eb = dosage1[unique_a, cell], dosage1[unique_b, cell]
            if min(np.clip(ea, -4, 9).sum(), np.clip(eb, -4, 9).sum()) < 5:
                continue
            if min((ea > 1.5).sum(), (eb > 1.5).sum()) < 2:
                continue
            result[cell] = (gain, parents[a], parents[b])
            break
    return result


def reconstruct(ref, alt, names, threads):
    model = ReadModel(ref, alt)
    n = ref.shape[1]
    all_cells = np.arange(n)
    keep = np.ones(n, dtype=bool)
    tree, g, branches, lca, placement = infer_singlets(model, keep, threads)
    model.calibrate(g, keep, rounds=2)
    odds = model.odds()
    branches, lca = clades_and_lca(tree, n)
    g, placement = place_mutations(odds, branches, model.error)
    dosages = model.doublet_odds() if n >= 4 else (odds, odds)
    mixtures = decompose(g, branches, lca, placement, odds, dosages, all_cells, all_cells)
    # Drop the strongest candidates first so their inferred profiles cannot
    # supply parental support for weaker candidates.
    limit = min(n - 2, int(0.18 * n + 0.5))
    excluded = sorted(mixtures, key=lambda c: (-mixtures[c][0], c))[:limit]
    keep[excluded] = False
    old_tree = tree

    for _ in range(2):
        tree, g, branches, lca, placement = infer_singlets(model, keep, threads, old_tree)
        padded = np.zeros(ref.shape, dtype=np.int8)
        padded[:, keep] = g
        model.calibrate(padded, keep, rounds=1)
        odds = model.odds()
        g, placement = place_mutations(odds[:, keep], branches, model.error)
        dosages = model.doublet_odds() if n >= 4 else (odds, odds)
        stable = decompose(g, branches, lca, placement, odds, dosages, all_cells[keep], all_cells)
        selected = sorted(stable, key=lambda c: (-stable[c][0], c))[:limit]
        if set(selected) == set(excluded):
            break
        excluded = selected
        keep[:] = True
        keep[excluded] = False
    else:
        tree, g, branches, lca, placement = infer_singlets(model, keep, threads, old_tree)

    parents = all_cells[keep]
    calls = np.zeros(ref.shape, dtype=np.int8)
    calls[:, keep] = g
    doublets = []
    if len(excluded):
        pairs = np.triu_indices(len(parents), 1)
        membership = g.astype(float)
        ancestor_geno = np.zeros((len(g), len(branches)))
        valid = placement >= 0
        ancestor_geno[valid] = (branches[placement[valid]] @ branches.T >= branches.sum(axis=1) - 0.5)
        dosage1, dosage2 = (np.clip(x[:, excluded], -7, 22) for x in dosages)
        linear = membership.T @ dosage1
        shared = ancestor_geno.T @ (dosage2 - 2 * dosage1)
        for j, cell in enumerate(excluded):
            score = linear[pairs[0], j] + linear[pairs[1], j] + shared[lca[pairs], j]
            best = score.argmax()
            a, b = parents[pairs[0][best]], parents[pairs[1][best]]
            calls[:, cell] = calls[:, a] | calls[:, b]
            doublets.append({"cell": names[cell], "parent1": names[a], "parent2": names[b]})
    output_tree = format_tree(tree, np.asarray(names)[keep]) + ";"
    return output_tree, calls, doublets


def infer_singlets(model, keep, threads, old_tree=None):
    odds = model.odds()[:, keep]
    search_odds = np.clip(odds, -6, 11.5)
    warm = None
    if old_tree is not None:
        index = {cell: i for i, cell in enumerate(np.flatnonzero(keep))}
        warm = format_tree(restrict_tree(old_tree, index), np.arange(1, 1 + keep.sum()))
    tree, n = topology(fit_tree(search_odds, threads, warm))
    branches, lca = clades_and_lca(tree, n)
    g, placement = place_mutations(odds, branches, model.error)
    return tree, g, branches, lca, placement
EOF
cat > clt_infer/cli.py <<'EOF'
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .reconstruct import reconstruct


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    """Build the atlas in original site and cell order."""
    with np.load(input_npz, allow_pickle=False) as data:
        names = data["cell_names"].tolist()
        # Every tie is resolved in input order, so the search needs no RNG.
        with threadpool_limits(limits=threads, user_api="blas"):
            tree, genotypes, doublets = reconstruct(data["ref_counts"], data["alt_counts"],
                                                    names, threads)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tree.nwk").write_text(tree + "\n", encoding="utf-8")
    np.save(output / "genotypes.npy", genotypes)
    (output / "doublets.json").write_text(json.dumps({"doublets": doublets}, indent=2) + "\n",
                                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Reconstruct a single-cell lineage atlas.")
    parser.add_argument("--input", required=True, help="Input .npz read-count archive")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--seed", type=int, default=0, help="Seed accepted for reproducible runs")
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
EOF
# step 19
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/monitor.py')
s=p.read_text()
p.write_text(s[:s.index('class Monitor:')] + '''from threadpoolctl import threadpool_limits


class Monitor:
    """Filter discrete founder histories under the two-compartment assay model."""

    def __init__(self, G):
        unique, self.inverse, counts = np.unique(G.T, axis=0, return_inverse=True,
                                                 return_counts=True)
        self.G = unique.T.copy()
        self.prior = counts / counts.sum()
        self.multiplicity = counts[self.inverse]
        self.mean = self.G @ self.prior
        centered = self.G - self.mean[:, None]
        self.gram = (centered.T @ centered) / self.G.shape[0]
        self.step = 1 / max(np.linalg.eigvalsh(self.gram)[-1], 1e-8)

    def design(self, capacity, error, depth):
        self.error = error
        self.depth = depth
        gains = (1 - 2 * error) * 0.21 / 2
        rate = error + gains * self.mean
        # Typical contrast in the observation between two different founders.
        quality = 0.103**2 * depth * gains**2 / (rate * (1 - rate))
        quality = np.clip(quality, 0.08, 5)
        # Diminishing returns for founder pairs that already have probes
        # distinguishing them. Pairs distant at many unassayed loci cost more.
        distance = (self.G.sum(axis=0)[:, None] + self.G.sum(axis=0)[None, :]
                    - 2 * (self.G.T @ self.G))
        risk = distance * self.prior[:, None] * self.prior[None, :]
        benefit = -np.expm1(-0.60 * quality)
        chosen = []
        for _ in range(capacity):
            contrast = self.G * ((risk.sum(axis=1)[None, :] / 2) - self.G @ risk / 2)
            score = 4 * contrast.sum(axis=1) * benefit
            score[chosen] = -np.inf
            site = int(score.argmax())
            chosen.append(site)
            group = self.G[site]
            risk *= 1 - benefit[site] * (group[:, None] != group[None, :])
        self.panel = np.asarray(chosen)
        self.panel_genos = self.G[self.panel]
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.x = self.prior[None, :].copy()
            self.z = self.mean[self.panel][None, :].copy()
            self.reported = self.prior.copy()
            self.mass = np.ones(1)
            self.founder = np.zeros(1, dtype=int)
            self.rng = np.random.default_rng(68293)
            switch = 1.0

        self.renewal = renewal
        self.purity = purity
        self.switch = switch
        self.effect = (1 - lag) * renewal
        remaining_x = (1 - renewal) * self.x
        self.base_z = lag * self.z + (1 - lag) * (remaining_x @ self.panel_genos.T)

        p = self.mass
        current = (1 - switch) * np.bincount(self.founder, weights=p, minlength=len(self.prior))
        current += switch * self.prior
        g = self.panel_genos
        centered_f = self.G - (self.G @ current)[:, None]
        centered_panel = centered_f[self.panel]
        f_cov = (centered_f * current) @ centered_panel.T
        base = self.base_z - p @ self.base_z
        weighted_base = p[:, None] * base
        carry_f = (1 - switch) * centered_f[:, self.founder] @ weighted_base
        cross_f = carry_f + self.effect * f_cov
        cov = base.T @ weighted_base + self.effect * (
            carry_f[self.panel] + cross_f[self.panel].T)
        cov = (cov + cov.T) / 2
        ancestral = self.G @ remaining_x.T
        ancestral -= (ancestral @ p)[:, None]
        panel_by_history = centered_panel[:, self.founder].T
        cross_x = ancestral @ (weighted_base + self.effect * (1 - switch) *
                               p[:, None] * panel_by_history) + renewal * cross_f

        z_mean = p @ self.base_z + self.effect * (g @ current)
        conversion = (1 - 2 * self.error[self.panel]) * purity / 2
        assay = self.error[self.panel] + conversion * z_mean
        noise = assay * (1 - assay) / (0.92 * self.depth[self.panel] * conversion**2) + 0.001
        cross = np.vstack((cross_f, 1.55 * cross_x))
        choices = []
        usable = np.ones(len(self.panel), dtype=bool)
        for _ in range(count):
            total = np.maximum(np.diag(cov), 0) + noise
            value = np.einsum("ij,ij->j", cross, cross) / total
            value[~usable] = -np.inf
            site = int(value.argmax())
            choices.append(site)
            usable[site] = False
            reduction = cov[:, site] / total[site]
            cross -= cross[:, site, None] * reduction[None, :]
            cov -= np.outer(cov[:, site], reduction)

        self.selected = np.asarray(choices)
        return self.panel[self.selected]

    def update(self, alt, total):
        r = self.renewal
        g = self.panel_genos
        transition = np.broadcast_to(self.switch * self.prior,
                                     (len(self.mass), len(self.prior))).copy()
        transition[np.arange(len(self.mass)), self.founder] += 1 - self.switch
        log_weight = np.log(transition) + np.log(self.mass[:, None])
        for k, count, size in zip(self.selected, alt, total):
            if size == 0:
                continue
            error = self.error[self.panel[k]]
            response = error + (1 - 2 * error) * self.purity / 2 * (
                self.base_z[:, k, None] + self.effect * g[k])
            saturated = count / size
            comparison = (count * np.log(max(1e-12, saturated))
                          + (size - count) * np.log(max(1e-12, 1 - saturated)))
            log_likelihood = (count * np.log(response) + (size - count) * np.log1p(-response)
                              - comparison)
            # A small outlier component limits the effect of an atlas mismatch
            # at any one locus. A missing assay contributes no likelihood.
            log_weight += np.logaddexp(log_likelihood * 0.96, -7.25)
        joint = np.exp(log_weight - log_weight.max())
        joint /= joint.sum()
        influx = joint.sum(axis=0)
        posterior_x = (1 - r) * (joint.sum(axis=1) @ self.x) + r * influx
        discrepancy = posterior_x - ((1 - r) * self.reported + r * influx)
        target = influx + (3 * r / (1 + 3 * r**2)) * discrepancy
        report = self.project(target, influx)
        self.reported = (1 - r) * self.reported + r * report

        state, self.mass = self.compress(joint.ravel(), 512)
        parent, self.founder = np.divmod(state, len(self.prior))
        self.x = (1 - r) * self.x[parent]
        self.x[np.arange(len(state)), self.founder] += r
        self.z = self.base_z[parent] + self.effect * g[:, self.founder].T
        result = report[self.inverse] / self.multiplicity
        return result / result.sum()

    def compress(self, probability, limit):
        # Keep high-mass states exactly and sample the remaining distribution
        # systematically. Duplicated samples share a single stored history.
        if len(probability) <= limit:
            return np.arange(len(probability)), probability
        heavy = probability >= 1 / limit
        head = np.flatnonzero(heavy)
        slots = limit - len(head)
        if slots == 0:
            return head, probability[head] / probability[head].sum()
        tail = np.where(heavy, 0, probability)
        cumulative = np.cumsum(tail)
        residual = cumulative[-1]
        if residual <= 0:
            return head, probability[head] / probability[head].sum()
        points = ((np.arange(slots) + self.rng.random()) / slots) * residual
        sample, count = np.unique(np.searchsorted(cumulative, points, side="right"), return_counts=True)
        mass = np.concatenate((probability[head], count * (residual / slots)))
        return np.concatenate((head, sample)), mass / mass.sum()

    def project(self, target, start):
        if target.min() >= 0:
            return target / target.sum()
        state = extrapolated = start
        acceleration = 1.0
        for _ in range(18):
            value = extrapolated - self.step * (self.gram @ (extrapolated - target))
            ordered = np.sort(value)[::-1]
            thresholds = (np.cumsum(ordered) - 1) / np.arange(1, len(value) + 1)
            offset = thresholds[ordered > thresholds][-1]
            updated = np.maximum(value - offset, 0)
            next_acceleration = (1 + np.sqrt(1 + 4 * acceleration**2)) / 2
            extrapolated = updated + ((acceleration - 1) / next_acceleration) * (updated - state)
            state, acceleration = updated, next_acceleration
        return state / state.sum()


''' + s[s.index('def main():'):])
s=p.read_text()
s=s.replace('    model = Monitor(np.load', '    threadpool_limits(limits=1, user_api="blas")\n    model = Monitor(np.load')
p.write_text(s)
PY
# step 31
python3 - <<'PY'
from pathlib import Path
p=Path('src/Search.cpp')
s=p.read_text().replace('#include <fstream>', '#include <fstream>\n#include <cctype>\n#include <memory>')
s=s.replace('struct Move {','''struct ScratchTable {
    int width = 0, capacity = 0;
    std::unique_ptr<float[]> data;
    void reserve(int nodes, int sites) {
        width = sites;
        if (nodes * sites > capacity) {
            capacity = nodes * sites;
            data.reset(new float[capacity]);
        }
    }
    float *operator[](int node) { return data.get() + node * width; }
};

struct Move {''')
s=s.replace('SiteTable changed_q(nodes, sites), changed_in(nodes, sites);','''thread_local ScratchTable changed_q, changed_in, off_path, upward;
        changed_q.reserve(nodes, sites);
        changed_in.reserve(nodes, sites);
        off_path.reserve(nodes, sites);
        upward.reserve(nodes, sites);''')
s=s.replace('        SiteTable off_path(nodes, sites), upward(nodes, sites);\n','')
p.write_text(s)
PY
# step 45
python3 - <<'PY'
from pathlib import Path
p=Path('src/Search.hpp')
s=p.read_text().replace('Tree neighbor_join(const Matrix &input, bool soft);','Tree neighbor_join(const Matrix &input, bool soft);\nTree likelihood_join(const Matrix &input);')
p.write_text(s)
p=Path('src/Search.cpp')
s=p.read_text().replace('#include <numeric>','#include <numeric>\n#include <queue>')
ix=s.index('double certify(')
s=s[:ix]+'''Tree likelihood_join(const Matrix &input) {
    const int n = input.cells, m = input.sites;
    Tree tree(n);
    std::vector<float> sums((2 * n - 1) * m), best(m);
    std::copy(input.odds.begin(), input.odds.end(), sums.begin());
    for (int i = 0; i < n; ++i)
        for (int s = 0; s < m; ++s)
            best[s] = std::max(best[s], sums[i * m + s]);
    struct Pair {
        float gain;
        int a, b, generation;
        bool operator<(const Pair &other) const {
            if (gain != other.gain) return gain < other.gain;
            if (a != other.a) return a > other.a;
            return b > other.b;
        }
    };
    const auto score = [&](int a, int b) {
        float gain = 0;
        const float *left = sums.data() + a * m, *right = sums.data() + b * m;
        for (int s = 0; s < m; ++s)
            gain += std::max(0.0f, left[s] + right[s] - best[s]);
        return gain;
    };
    std::vector<bool> active(2 * n - 1);
    std::fill_n(active.begin(), n, true);
    std::priority_queue<Pair> candidates;
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            candidates.push({score(a, b), a, b, n});
    while (!candidates.empty()) {
        const Pair pair = candidates.top();
        candidates.pop();
        if (!active[pair.a] || !active[pair.b]) continue;
        if (pair.generation != tree.next && pair.gain > 0) {
            // Site maxima only increase, so stale scores are upper bounds.
            candidates.push({score(pair.a, pair.b), pair.a, pair.b, tree.next});
            continue;
        }
        const int v = tree.join(pair.a, pair.b);
        tree.root = v;
        active[pair.a] = active[pair.b] = false;
        active[v] = true;
        for (int s = 0; s < m; ++s) {
            sums[v * m + s] = sums[pair.a * m + s] + sums[pair.b * m + s];
            best[s] = std::max(best[s], sums[v * m + s]);
        }
        for (int u = 0; u < v; ++u)
            if (active[u]) candidates.push({score(u, v), u, v, tree.next});
    }
    tree.refresh();
    return tree;
}

'''+s[ix:]
p.write_text(s)
p=Path('src/main.cpp')
s=p.read_text().replace('''            if (certify(alternative, data, "") > certify(tree, data, ""))
                tree = std::move(alternative);''','''            if (certify(alternative, data, "") > certify(tree, data, ""))
                tree = std::move(alternative);
            if (spr) {
                alternative = likelihood_join(data);
                if (certify(alternative, data, "") > certify(tree, data, ""))
                    tree = std::move(alternative);
            }''')
p.write_text(s)
PY
# step 49
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text()
a=s.index('def place_mutations(')
b=s.index('\ndef decompose(',a)
s=s[:a]+'''def place_mutations(odds, branches, error, extra_evidence=None):
    # Learn a mild branch prior from markers with unambiguous placements.
    evidence = np.clip(odds, -6, 16) @ branches.T
    if extra_evidence is not None:
        evidence += extra_evidence
    size = branches.sum(axis=1)
    penalty = np.where(size == 1, 2.8, 2.0) + 13 * error
    preliminary = evidence - penalty
    winner = preliminary.argmax(axis=1)
    best = preliminary[np.arange(len(winner)), winner]
    second = np.partition(preliminary, -2, axis=1)[:, -2]
    unambiguous = np.clip((best - np.maximum(second, 0)) / 3, 0, 1)
    supported_branches = np.bincount(winner, weights=unambiguous, minlength=len(size))
    prior = np.log1p(0.55 * supported_branches)
    prior[-1] -= 1.5  # the biological model introduces mutations below the root
    scores = preliminary + prior
    winner = scores.argmax(axis=1)
    supported = ((scores[np.arange(len(winner)), winner] > 0)
                 & (evidence[np.arange(len(winner)), winner] > 0.5))
    calls = (branches[winner] * supported[:, None]).astype(np.int8)
    return calls, np.where(supported, winner, -1)
''' + s[b:]
s=s.replace('''        best_single = single[:, cell].max()
        ranked''','''        if own is None:
            best_single = single[:, cell].max()
        else:
            candidates = single[:, cell].copy()
            candidates[own] = -np.inf
            # A droplet can create its own private marker calls during tree
            # fitting. Those calls cannot establish a competing lineage.
            private = (g[:, own] != 0) & (g.sum(axis=1) == 1)
            held_out = single[own, cell] - singlet_odds[private, cell].sum()
            best_single = max(candidates.max(), held_out - 12)
        ranked''')
s=s.replace('''            if gain < 7:''','''            if gain < (9 if own is None else 13):''')
s=s.replace('''            if min((ea > 1.5).sum(), (eb > 1.5).sum()) < 2:
                continue''','''            support = min((ea > 1.5).sum(), (eb > 1.5).sum())
            if support < 2:
                # One-sided evidence needs a well-resolved counterpart and
                # much stronger dosage support across the paired profile.
                if support < 1 or gain < 26 or max((ea > 1.5).sum(), (eb > 1.5).sum()) < 5:
                    continue''')
p.write_text(s)
p=Path('clt_infer/read_model.py')
s=p.read_text()
s=s.replace('''            score -= 9 * error''','''            score -= 12 * error + (1.3 if error > 0.05 else 0)''')
s=s.replace('''        return estimates[:, None]''','''        return estimates[:, None]''')
p.write_text(s)
PY
# step 62
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/read_model.py')
s=p.read_text()
a=s.index('    def doublet_odds(')
s=s[:a]+'''    def profile_sites(self, keep, branches):
        """Marginalize background error for each possible mutation branch."""
        n = len(branches)
        shape = (len(self.depth), n + 1)
        marginal = np.full(shape, -np.inf)
        best = np.full(shape, -np.inf)
        fitted = np.broadcast_to(self.error, shape).copy()
        active_sites = self.covered[:, keep].any(axis=1)
        for factor in (0.52, 0.72, 1.0, 1.35, 1.85):
            error = np.clip(self.error * factor, 0.00025, 0.295)
            wild = self.binomial(error)
            hom = self.binomial(1 - error)
            middle = self.amplification(error, self.balance, self.concentration)
            het = np.logaddexp(np.log(self.dropout / 2) + np.logaddexp(wild, hom),
                               np.log1p(-self.dropout) + middle)
            reference = wild[:, keep].sum(axis=1)
            evidence = np.empty(shape)
            evidence[:, :n] = (het[:, keep] - wild[:, keep]) @ branches.T
            evidence[:, n] = 0
            evidence += (reference - 1.7 * np.log(factor)**2 - 9 * error[:, 0])[:, None]
            marginal = np.logaddexp(marginal, evidence)
            improve = evidence > best
            np.copyto(fitted, error, where=improve)
            np.maximum(best, evidence, out=best)
        odds = marginal[:, :n] - marginal[:, n, None]
        odds[~active_sites] = 0
        return odds, fitted

'''+s[a:]
p.write_text(s)
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('def place_mutations(odds, branches, error, extra_evidence=None):','def place_mutations(odds, branches, error, extra_evidence=None, profiled=None):')
s=s.replace('''    if extra_evidence is not None:
        evidence += extra_evidence''','''    if profiled is not None:
        evidence = 0.65 * profiled + 0.35 * evidence
    if extra_evidence is not None:
        evidence += extra_evidence''')
s=s.replace('''    parents = all_cells[keep]
    calls =''','''    profile, _ = model.profile_sites(keep, branches)
    g, placement = place_mutations(model.odds()[:, keep], branches, model.error, profiled=profile)
    parents = all_cells[keep]
    calls =''')
s=s.replace('''        for j, cell in enumerate(excluded):
            score = linear[pairs[0], j] + linear[pairs[1], j] + shared[lca[pairs], j]
            best = score.argmax()
            a, b = parents[pairs[0][best]], parents[pairs[1][best]]
            calls[:, cell] = calls[:, a] | calls[:, b]
            doublets.append({"cell": names[cell], "parent1": names[a], "parent2": names[b]})''','''        assignments = []
        for j in range(len(excluded)):
            score = linear[pairs[0], j] + linear[pairs[1], j] + shared[lca[pairs], j]
            best = score.argmax()
            assignments.append((pairs[0][best], pairs[1][best]))
        extra = np.zeros(profile.shape)
        for j, (a, b) in enumerate(assignments):
            copies = branches[:, a] + branches[:, b]
            extra[:, copies == 1] += dosage1[:, j, None]
            extra[:, copies == 2] += dosage2[:, j, None]
        g, placement = place_mutations(model.odds()[:, keep], branches, model.error,
                                       extra_evidence=0.58 * extra, profiled=profile)
        calls[:, keep] = g
        for cell, (a, b) in zip(excluded, assignments):
            a, b = parents[a], parents[b]
            calls[:, cell] = calls[:, a] | calls[:, b]
            doublets.append({"cell": names[cell], "parent1": names[a], "parent2": names[b]})''')
p.write_text(s)
PY
# step 70
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/read_model.py')
s=p.read_text().replace('''    def calibrate(self, genotypes, keep, rounds=2):''','''    def calibrate(self, genotypes, keep, rounds=2, mutant_weights=None):''').replace('''        het_mask = genotypes * self.covered * keep[None, :]
        nonmutant''','''        training_calls = genotypes if mutant_weights is None else mutant_weights
        het_mask = training_calls * self.covered * keep[None, :]
        nonmutant''')
s=s.replace('''            # A common relative amplification bias acts on allele dosage.
            shifted = dosage * self.balance / (
                dosage * self.balance + (1 - dosage) * (1 - self.balance))
            components[dosage] = self.amplification(self.error, shifted, self.concentration)''','''            components[dosage] = self.amplification(self.error, np.array([dosage]),
                                                     self.concentration)''')
p.write_text(s)
p=Path('clt_infer/reconstruct.py')
s=p.read_text()
a=s.index('def decompose(')
s=s[:a]+'''def calibration_weights(odds, branches, error):
    """Find markers that still support a cell's genotype without its own reads."""
    clipped = np.clip(odds, -6, 16)
    evidence = clipped @ branches.T
    size = branches.sum(axis=1)
    adjustment = np.where(size == 1, 2.8, 2.0) + 13 * error
    evidence -= adjustment
    weights = np.zeros(clipped.shape)
    for cell, membership in enumerate(branches.T):
        belongs = membership.astype(bool)
        if belongs.all():
            continue
        present = evidence[:, belongs].max(axis=1) - clipped[:, cell]
        absent = np.maximum(0, evidence[:, ~belongs].max(axis=1))
        support = present - absent
        weights[:, cell] = np.clip(support / 1.2, 0, 1)
    return weights


'''+s[a:]
s=s.replace('''    model.calibrate(g, keep, rounds=2)''','''    weight = calibration_weights(model.odds(), branches, model.error)
    model.calibrate(g, keep, rounds=2, mutant_weights=weight)''')
s=s.replace('''        model.calibrate(padded, keep, rounds=1)''','''        weight = np.zeros(ref.shape)
        weight[:, keep] = calibration_weights(model.odds()[:, keep], branches, model.error)
        model.calibrate(padded, keep, rounds=1, mutant_weights=weight)''')
p.write_text(s)
PY
# step 76
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('def decompose(g, branches, lca, placement, singlet_odds, doublet_odds, parents, queries):',
'''def decompose(g, branches, lca, placement, singlet_odds, doublet_odds,
              parents, queries, model):''')
s=s.replace('''        ranked = np.argsort(-score, kind="stable")''','''        ranked = np.argsort(-score, kind="stable")
        fraction = (model.alt[:, cell] - model.error[:, 0] * model.depth[:, cell]) / (
            np.maximum(1, model.depth[:, cell]) * (1 - 2 * model.error[:, 0]))
        balanced = (model.depth[:, cell] >= 4) & (fraction > 0.075) & (fraction < 0.94)''')
a=s.index('            unique_a = ')
b=s.index('            result[cell]',a)
s=s[:a]+'''            unique_a = (g[:, a] == 1) & (g[:, b] == 0)
            unique_b = (g[:, b] == 1) & (g[:, a] == 0)
            ea, eb = dosage1[unique_a, cell], dosage1[unique_b, cell]
            strength = min(np.clip(ea, -4, 9).sum(), np.clip(eb, -4, 9).sum())
            support_a, support_b = (ea > 1.5).sum(), (eb > 1.5).sum()
            if min(support_a, support_b) >= 2 and strength >= 4:
                result[cell] = (gain, parents[a], parents[b])
                break
            if (min(support_a, support_b) >= 1 and max(support_a, support_b) >= 5
                    and strength >= 0.5 and gain >= 17):
                result[cell] = (gain, parents[a], parents[b])
                break
            # Nested profiles can differ only by a dosage shift along the
            # descendant branch. Require both dosage classes to be observed.
            two = fraction[balanced & (g[:, a] == 1) & (g[:, b] == 1)]
            one = fraction[balanced & (unique_a | unique_b)]
            if gain < 21 or min(len(one), len(two)) < 8:
                continue
            difference = two.mean() - one.mean()
            deviation = np.sqrt(one.var() / len(one) + two.var() / len(two))
            if difference < max(0.11, 2.45 * deviation):
                continue
''' + s[b:]
s=s.replace('''dosages, all_cells, all_cells)''','''dosages, all_cells, all_cells, model)''').replace('''dosages, all_cells[keep], all_cells)''','''dosages, all_cells[keep], all_cells, model)''')
p.write_text(s)
PY
# step 80
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('from scipy.special import expit','from scipy.optimize import linear_sum_assignment\nfrom scipy.special import expit')
s=s.replace('def place_mutations(odds, branches, error, extra_evidence=None, profiled=None):',
'''def place_mutations(odds, branches, error, extra_evidence=None, profiled=None):''')
origin='''    calls = (branches[winner] * supported[:, None]).astype(np.int8)
    return calls, np.where(supported, winner, -1)'''
replacement='''    if profiled is not None:
        # Favor an observed marker on each proper internal branch. Dummies
        # permit a branch to remain unmarked when its support is too weak.
        internal = np.flatnonzero((size > 1) & (size < branches.shape[1]))
        strongest = np.maximum(0, scores[np.arange(len(winner)), winner])
        relative = scores[:, internal] - strongest[:, None]
        plausible = (unambiguous[:, None] < 0.8) & (evidence[:, internal] > 1.5)
        plausible |= (winner[:, None] == internal) & supported[:, None]
        benefit = np.where(plausible, relative + 1.1, -1)
        benefit = np.column_stack((benefit.T, np.zeros((len(internal), len(internal)))))
        row, col = linear_sum_assignment(benefit, maximize=True)
        moves = (col < len(winner)) & (benefit[row, col] > 0)
        chosen = col[moves]
        winner[chosen] = internal[row[moves]]
        supported[chosen] = True
    calls = (branches[winner] * supported[:, None]).astype(np.int8)
    return calls, np.where(supported, winner, -1)'''
assert origin in s
s=s.replace(origin,replacement)
p.write_text(s)
PY
# step 88
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/monitor.py')
s=p.read_text()
a=s.index('class Monitor:')
s=s[:a]+'''def marker_confidence(genotypes, ref, alt):
    """Downweight probes with strong read support outside their atlas clade."""
    depth = ref + alt
    ref_fraction = np.divide(ref, depth, out=np.ones_like(depth, dtype=float), where=depth > 0)
    wild = genotypes == 0
    usable = wild & (ref_fraction >= 0.64)
    epsilon = (np.sum(alt * usable, axis=1) + 0.18) / (np.sum(depth * usable, axis=1) + 24)
    epsilon = np.clip(epsilon[:, None], 0.0008, 0.28)
    alternative = np.maximum(0.32, epsilon + 0.12)
    ratio = alt * np.log(alternative / epsilon) + ref * np.log((1 - alternative) / (1 - epsilon))
    evidence = np.clip((ratio - 2.8) / 3, 0, 1)
    compatible = np.sum(evidence * genotypes, axis=1)
    outliers = np.sum(evidence * wild, axis=1)
    replication = 1 - np.exp(-compatible / 2)
    precision = (compatible + 3.5) / (compatible + 3.5 + 2.5 * outliers)
    return np.clip(precision * (0.65 + 0.35 * replication), 0.24, 1)


def choose_probes(covariance, cross, noise, count):
    """Greedy weighted reduction of conditional prediction variance."""
    covariance = covariance.copy()
    cross = cross.copy()
    usable = np.ones(len(noise), dtype=bool)
    choices = []
    for _ in range(count):
        total = np.maximum(np.diag(covariance), 0) + noise
        value = np.einsum("ij,ij->j", cross, cross) / total
        value[~usable] = -np.inf
        site = int(value.argmax())
        choices.append(site)
        usable[site] = False
        reduction = covariance[:, site] / total[site]
        cross -= cross[:, site, None] * reduction[None, :]
        covariance -= np.outer(covariance[:, site], reduction)
    return choices


'''+s[a:]
s=s.replace('''    def __init__(self, G):''','''    def __init__(self, G, confidence=None):
        self.confidence = np.ones(len(G)) if confidence is None else confidence''')
s=s.replace('''        quality = np.clip(quality, 0.08, 5)''','''        quality = np.clip(quality * self.confidence**2, 0.04, 8)''')
s=s.replace('''        benefit = -np.expm1(-0.60 * quality)
        chosen = []
        for _ in range(capacity):''','''        benefit = -np.expm1(-0.32 * quality)
        # Reserve several high-sensitivity probes for weak turnover, then
        # extend coverage to lineage pairs left poorly distinguished.
        centered = self.G - self.mean[:, None]
        genotype_covariance = (centered * self.prior) @ centered.T
        weak_effect = 0.058
        noise = rate * (1 - rate) / (0.92 * depth * gains**2 * self.confidence**2)
        chosen = choose_probes(weak_effect**2 * genotype_covariance,
                               weak_effect * genotype_covariance, noise, capacity // 4)
        for site in chosen:
            group = self.G[site]
            risk *= 1 - benefit[site] * (group[:, None] != group[None, :])
        for _ in range(capacity - len(chosen)):''')
a=s.index('        cross = np.vstack((cross_f, 1.55 * cross_x))')
b=s.index('        return self.panel[self.selected]',a)
s=s[:a]+'''        cross = np.vstack((cross_f, 1.55 * cross_x))
        noise /= self.confidence[self.panel]**1.5
        self.selected = np.asarray(choose_probes(cov, cross, noise, count))
'''+s[b:]
s=s.replace('''            log_weight += np.logaddexp(log_likelihood * 0.96, -7.25)''','''            confidence = self.confidence[self.panel[k]]
            log_weight += np.logaddexp(log_likelihood * (0.72 + 0.24 * confidence),
                                       -5.25 - 2 * confidence)''')
s=s.replace('''    with np.load(args.input, allow_pickle=False) as data:
        names = data['cell_names'].tolist()
    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    keep = [c not in excluded for c in names]
    threadpool_limits(limits=1, user_api="blas")
    model = Monitor(np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float))''','''    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    with np.load(args.input, allow_pickle=False) as data:
        keep = [c not in excluded for c in data['cell_names'].tolist()]
        genotypes = np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float)
        confidence = marker_confidence(genotypes, data['ref_counts'][:, keep],
                                       data['alt_counts'][:, keep])
    threadpool_limits(limits=1, user_api="blas")
    model = Monitor(genotypes, confidence)''')
p.write_text(s)
PY
# step 102
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/read_model.py')
s=p.read_text().replace('from scipy.special import betainc, expit, logsumexp','from scipy.optimize import minimize\nfrom scipy.special import betainc, expit, logsumexp')
a=s.index('    def doublet_odds(')
s=s[:a]+'''    def fitted_singlet_score(self, cell, genotype):
        """Profile a competing singlet over the admitted amplification parameters."""
        rows = genotype.astype(bool) & self.covered[:, cell]
        if not rows.any():
            return 0.0
        ref, alt = self.ref[rows, cell], self.alt[rows, cell]
        error = self.error[rows, 0]
        adjusted = error + (1 - 2 * error) * NODES[:, None]
        kernel = np.log(adjusted) * alt + np.log1p(-adjusted) * ref
        wild = np.log(error) * alt + np.log1p(-error) * ref
        hom = np.log1p(-error) * alt + np.log(error) * ref

        def objective(parameters):
            mu, rho, dropout = parameters
            cdf = betainc(mu * rho, (1 - mu) * rho, EDGES)
            masses = np.maximum(np.diff(cdf), 1e-300)
            continuous = logsumexp(kernel + np.log(masses)[:, None], axis=0)
            model = np.logaddexp(np.log(dropout / 2) + np.logaddexp(wild, hom),
                                 np.log1p(-dropout) + continuous)
            return -float(np.clip(model - wild, -7, 22).sum())

        natural = (self.balance[cell], min(self.concentration[cell], 12), self.dropout[cell])
        result = minimize(objective, natural, method="L-BFGS-B",
                          bounds=((0.19, 0.68), (0.68, 14), (0.03, 0.86)),
                          options={"maxiter": 24})
        return -min(result.fun, objective(natural))

'''+s[a:]
p.write_text(s)
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('''    result = {}
    for cell in queries:''','''    result = {}
    frequencies = g.sum(axis=1)
    for cell in queries:''')
s=s.replace('''            private = (g[:, own] != 0) & (g.sum(axis=1) == 1)
            held_out = single[own, cell] - singlet_odds[private, cell].sum()
            best_single = max(candidates.max(), held_out - 12)''','''            private = (g[:, own] != 0) & (frequencies == 1)
            held_out = single[own, cell] - singlet_odds[private, cell].sum()
            best_single = max(candidates.max(), held_out - 8)''')
s=s.replace('''        for choice in ranked[: min(100, len(ranked))]:''','''        flexible_null = None
        for choice in ranked[:100]:''')
a=s.index('''            if (min(support_a, support_b) >= 1''')
b=s.index('''            result[cell] = (gain, parents[a], parents[b])
            break
    return result''',a)
s=s[:a]+'''            # For weak or purely dosage-based evidence, allow each competing
            # singlet to refit allele balance, dispersion and dropout first.
            prevalence_a = frequencies[unique_a & (dosage1[:, cell] > 1.5)]
            prevalence_b = frequencies[unique_b & (dosage1[:, cell] > 1.5)]
            weak_conflict = (min(support_a, support_b) >= 1 and max(support_a, support_b) >= 5
                             and strength >= 0 and gain >= 14
                             and min(prevalence_a.max(), prevalence_b.max()) >= 2)
            two = fraction[balanced & (g[:, a] == 1) & (g[:, b] == 1)]
            one = fraction[balanced & (unique_a | unique_b)]
            two_doses = False
            if min(len(one), len(two)) >= 7:
                difference = two.mean() - one.mean()
                deviation = np.sqrt(one.var() / len(one) + two.var() / len(two))
                two_doses = difference >= max(0.09, 2.15 * deviation)
            only_one_copy = len(two) < 3 and len(one) >= 22 and gain >= 16
            if not (weak_conflict or two_doses or only_one_copy):
                continue
            if flexible_null is None:
                best_profiles = np.argsort(-single[:, cell], kind="stable")[:4]
                # Optimize unique profiles once, including the candidate's
                # own genotype when it is still represented by a singlet.
                profiles = np.unique(g[:, best_profiles].T, axis=0)
                flexible_null = max(best_single, *(model.fitted_singlet_score(cell, h)
                                                    for h in profiles))
            gain = score[choice] - flexible_null
            if gain < (8 if weak_conflict else 12):
                continue
''' + s[b:]
p.write_text(s)
PY
# step 104
python3 - <<'PY'
from pathlib import Path
p=Path('src/Search.cpp')
s=p.read_text()
s=s.replace('''    int accepted = 0;

    const auto graft''','''    int accepted = 0;
    threads = std::min(threads, nodes);
    constexpr double minimum_gain = 0.002;

    const auto graft''')
a=s.index('    // Cheap NNI sweeps')
s=s[:a]+'''    const auto change_root = [&](Move move) {
        tree.reroot(move.source, move.target);
        scorer.refresh(tree);
        ++accepted;
    };

    const auto best_reroot = [&]() {
        #pragma omp parallel for num_threads(threads) if(threads > 1) schedule(dynamic, 4)
        for (int v = tree.leaves; v < nodes; ++v) moves[v] = scorer.reroot(tree, v);
        Move best;
        for (int v = tree.leaves; v < nodes; ++v) if (moves[v].gain > best.gain) best = moves[v];
        return best;
    };

    // With a short iteration budget, evaluate the entire neighborhood before
    // spending an iteration. Small trees can use steepest ascent throughout.
    if (tree.leaves <= 24 || iterations <= 4) {
        while (accepted < iterations) {
            #pragma omp parallel for num_threads(threads) if(threads > 1) schedule(dynamic, 4)
            for (int v = 0; v < nodes; ++v)
                moves[v] = spr ? scorer.spr(tree, v) : scorer.nni(tree, v);
            Move best;
            for (Move move : moves) if (move.gain > best.gain) best = move;
            const Move root_move = reroot ? best_reroot() : Move{};
            if (root_move.gain > std::max(best.gain, minimum_gain)) change_root(root_move);
            else if (best.gain > minimum_gain) graft(best);
            else break;
        }
        return tree;
    }

'''+s[a:]
s=s.replace('''move.gain > 0.002''','''move.gain > minimum_gain''').replace('''best.gain > 0.002''','''best.gain > minimum_gain''')
s=s.replace('''        if (move.gain > minimum_gain) {
            tree.reroot(move.source, move.target);
            scorer.refresh(tree);
            ++accepted;
        }''','''        if (move.gain > minimum_gain) change_root(move);''')
a=s.index('''        if (reroot && accepted < iterations) {''')
b=s.index('''        if (accepted == start)''',a)
s=s[:a]+'''        if (reroot && accepted < iterations) {
            const Move best = best_reroot();
            if (best.gain > minimum_gain) change_root(best);
        }
'''+s[b:]
p.write_text(s)
PY
# step 108
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('from scipy.optimize import linear_sum_assignment\n','')
a=s.index('    if profiled is not None:\n        # Favor')
b=s.index('    calls =',a)
s=s[:a]+s[b:]
a=s.index('def decompose(')
s=s[:a]+'''def ancestor_genotypes(branches, placement):
    genotypes = np.zeros((len(placement), len(branches)))
    supported = placement >= 0
    # A marker predates an ancestor if its clade contains that ancestor.
    genotypes[supported] = (branches[placement[supported]] @ branches.T
                            >= branches.sum(axis=1)[None, :] - 0.5)
    return genotypes


'''+s[a:]
a=s.index('    tree_genotypes =')
b=s.index('    part =',a)
s=s[:a]+s[b:]
s=s.replace('    overlap = tree_genotypes.T @ (dosage2 - 2 * dosage1)',
            '    overlap = ancestor_genotypes(branches, placement).T @ (dosage2 - 2 * dosage1)')
s=s.replace('''    profile, _ = model.profile_sites(keep, branches)
    g, placement = place_mutations(model.odds()[:, keep], branches, model.error, profiled=profile)''','''    profile = model.profile_sites(keep, branches)
    singlet_odds = model.odds()[:, keep]
    g, placement = place_mutations(singlet_odds, branches, model.error, profiled=profile)''')
s=s.replace('''        membership = g.astype(float)
        ancestor_geno = np.zeros((len(g), len(branches)))
        valid = placement >= 0
        ancestor_geno[valid] = (branches[placement[valid]] @ branches.T >= branches.sum(axis=1) - 0.5)
        dosage1, dosage2 = (np.clip(x[:, excluded], -7, 22) for x in dosages)
        linear = membership.T @ dosage1
        shared = ancestor_geno.T @ (dosage2 - 2 * dosage1)''','''        dosage1, dosage2 = (np.clip(x[:, excluded], -7, 22) for x in dosages)
        linear = g.astype(float).T @ dosage1
        shared = ancestor_genotypes(branches, placement).T @ (dosage2 - 2 * dosage1)''')
s=s.replace('''        g, placement = place_mutations(model.odds()[:, keep], branches, model.error,
                                       extra_evidence=0.58 * extra, profiled=profile)''','''        g, _ = place_mutations(singlet_odds, branches, model.error,
                               extra_evidence=0.58 * extra, profiled=profile)''')
p.write_text(s)
p=Path('clt_infer/read_model.py')
s=p.read_text()
s=s.replace('''        best = np.full(shape, -np.inf)
        fitted = np.broadcast_to(self.error, shape).copy()
''','')
s=s.replace('''            improve = evidence > best
            np.copyto(fitted, error, where=improve)
            np.maximum(best, evidence, out=best)
''','')
s=s.replace('''        return odds, fitted''','''        return odds''')
p.write_text(s)
p=Path('clt_infer/monitor.py')
s=p.read_text().replace('''        target = influx + (3 * r / (1 + 3 * r**2)) * discrepancy''','''        burden_weight = 3.5
        target = influx + (burden_weight * r / (1 + burden_weight * r**2)) * discrepancy''').replace('''        state, self.mass = self.compress(joint.ravel(), 512)''','''        budget = 768 if self.effect < 0.12 else 512
        state, self.mass = self.compress(joint.ravel(), budget)''')
p.write_text(s)
PY
# step 110
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text().replace('''        elif ch == ")":
            stack[-2].append(tuple(stack.pop()))''','''        elif ch == ")":
            children = tuple(stack.pop())
            stack[-1].append(children)''')
s=s.replace('''    return calls, np.where(supported, winner, -1)

def calibration_weights''','''    return calls, np.where(supported, winner, -1)


def calibration_weights''')
s=s.replace('''    n = ref.shape[1]
    all_cells''','''    n = ref.shape[1]
    if n < 2:
        raise ValueError("At least two barcodes are required for a binary lineage atlas")
    all_cells''')
s=s.replace('''    odds = model.odds()
    branches, lca = clades_and_lca(tree, n)
    g, placement''','''    odds = model.odds()
    g, placement''')
s=s.replace('''    tree, g, branches, lca, placement = infer_singlets(model, keep, threads)
    weight''','''    tree, g, branches, lca, _ = infer_singlets(model, keep, threads)
    weight''')
s=s.replace('''        tree, g, branches, lca, placement = infer_singlets(model, keep, threads, old_tree)
        padded''','''        tree, g, branches, lca, _ = infer_singlets(model, keep, threads, old_tree)
        padded''')
s=s.replace('''        tree, g, branches, lca, placement = infer_singlets(model, keep, threads, old_tree)

    profile''','''        tree, _, branches, lca, _ = infer_singlets(model, keep, threads, old_tree)

    profile''')
s=s.replace('''    model = ReadModel(ref, alt)
    n = ref.shape[1]
    if n < 2:
        raise ValueError("At least two barcodes are required for a binary lineage atlas")
    all_cells''','''    n = ref.shape[1]
    if n < 2:
        raise ValueError("At least two barcodes are required for a binary lineage atlas")
    model = ReadModel(ref, alt)
    all_cells''')
p.write_text(s)
PY
# step 111
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/reconstruct.py')
s=p.read_text()
a=s.index('def fit_tree(')
b=s.index('\n\ndef topology(',a)
s=s[:a]+'''def fit_tree(odds, threads, warm=None, restart=False):
    """Use local leaf indices in the native search and its warm start."""
    with TemporaryDirectory(prefix="clt-") as directory:
        path = Path(directory) / "matrix.txt"
        np.savetxt(path, expit(-odds), fmt="%.9g", header="HAPLOID", comments="")
        base_args = [str(ENGINE), "-v", "-r", "-u", "-T", str(threads)]

        def run(initial=None):
            args = base_args if initial is None else [*base_args, "-i", str(initial)]
            proc = subprocess.run([*args, str(path)], text=True, capture_output=True, check=True)
            fields = dict(line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line)
            return (float(fields["Maximum log-likelihood"]),
                    fields["Constructed single cell phylogeny"].rstrip(";"))

        if warm is None:
            return run()[1]
        initial = Path(directory) / "initial.nwk"
        initial.write_text(warm + ";\\n", encoding="utf-8")
        best = run(initial)
        if restart:
            alternative = run()
            if alternative[0] > best[0] + 0.001:
                best = alternative
        return best[1]
''' + s[b:]
s=s.replace('''    for _ in range(2):
        tree, g, branches, lca, _ = infer_singlets(model, keep, threads, old_tree)''','''    for stage in range(2):
        tree, g, branches, lca, _ = infer_singlets(model, keep, threads, old_tree,
                                                   restart=stage == 0 and bool(excluded))''')
s=s.replace('''def infer_singlets(model, keep, threads, old_tree=None):''','''def infer_singlets(model, keep, threads, old_tree=None, restart=False):''')
s=s.replace('''topology(fit_tree(search_odds, threads, warm))''','''topology(fit_tree(search_odds, threads, warm, restart))''')
p.write_text(s)
PY
