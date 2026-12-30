#!/bin/bash
set -eu
cd /workspace
# item_18
cat > src/CltLocalSearch.cpp <<'EOF'
#include "CltLocalSearch.hpp"
#include "CltGenotype.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {
constexpr double minGain = 1e-8;

struct Tree {
    std::vector<int> parent, left, right, label, order;
    int root;

    explicit Tree(const MarginalTree &tree)
        : parent(tree.GetTotNodesNum()), left(parent.size(), -1),
          right(left), label(left), root(tree.GetRoot())
    {
        for (int v = 0; v < size(); ++v) {
            parent[v] = v == root ? -1 : tree.GetParent(v);
            if (tree.IsLeaf(v)) {
                label[v] = tree.GetLabel(v) - 1;
            } else {
                left[v] = tree.GetLeftDescendant(v);
                right[v] = tree.GetRightDescendant(v);
            }
        }
        rebuildOrder();
    }

    int size() const { return parent.size(); }
    bool leaf(int v) const { return left[v] < 0; }

    int sibling(int v) const {
        int p = parent[v];
        return left[p] == v ? right[p] : left[p];
    }

    void visit(int v) {
        if (!leaf(v)) {
            visit(left[v]);
            visit(right[v]);
        }
        order.push_back(v);
    }

    void rebuildOrder() {
        order.clear();
        visit(root);
    }

    void replaceChild(int p, int child, int replacement) {
        if (p < 0) root = replacement;
        else if (left[p] == child) left[p] = replacement;
        else right[p] = replacement;
        parent[replacement] = p;
    }

    void cut(int src) {
        int p = parent[src];
        replaceChild(parent[p], p, sibling(src));
    }

    bool canRegraft(int src, int dst) const {
        if (src == root || dst == parent[src] || dst == sibling(src)) return false;
        for (int v = dst; v >= 0; v = parent[v]) {
            if (v == src) return false;
        }
        return true;
    }

    void regraft(int src, int dst) {
        int p = parent[src];
        cut(src);
        replaceChild(parent[dst], dst, p);
        left[p] = src;
        right[p] = dst;
        parent[dst] = p;
        rebuildOrder();
    }

    bool canReroot(int src, int dst) const {
        if (dst == src || parent[dst] == src) return false;
        for (int v = parent[dst]; v >= 0; v = parent[v]) {
            if (v == src) return true;
        }
        return false;
    }

    void reroot(int src, int dst) {
        int child = dst, v = parent[dst], previous = -1;
        while (v != src) {
            int up = parent[v];
            if (previous >= 0) replaceChild(previous, sibling(child), v);
            previous = v;
            child = v;
            v = up;
        }
        int other = sibling(child);
        // After reversing the path, each node retains its original off-path child.
        // The old root's two incident edges become a single edge.
        replaceChild(previous, child == left[previous] ? left[previous] : right[previous], other);
        left[src] = dst;
        right[src] = parent[dst];
        parent[right[src]] = src;
        parent[dst] = src;
        rebuildOrder();
    }

    void mark(int v, std::vector<int> &calls) const {
        if (leaf(v)) calls[label[v]] = 1;
        else {
            mark(left[v], calls);
            mark(right[v], calls);
        }
    }

    std::string newick(int v, const std::vector<std::string> &names) const {
        if (!leaf(v)) return "(" + newick(left[v], names) + "," + newick(right[v], names) + ")";
        const std::string name = names.empty() ? std::to_string(label[v] + 1) : names.at(label[v]);
        if (!name.empty() && name.find_first_of(" \t\r\n(),:;[]'") == std::string::npos) return name;
        std::string escaped = "'";
        for (char c : name) {
            escaped += c;
            if (c == '\'') escaped += c;
        }
        return escaped + "'";
    }
};

// Row-major tables put the complete site vector for one clade in contiguous memory.
class Table {
public:
    Table(int nodes, int sites) : data(static_cast<size_t>(nodes) * sites), stride(sites) {}
    double *operator[](int node) { return data.data() + static_cast<size_t>(node) * stride; }
    const double *operator[](int node) const { return data.data() + static_cast<size_t>(node) * stride; }

private:
    std::vector<double> data;
    int stride;
};

enum MoveType { SPR, REROOT };
struct Move {
    int src = -1, dst = -1;
    double gain = minGain;
    MoveType type = SPR;

    void consider(int u, int v, double delta, MoveType kind = SPR) {
        if (delta > gain) {
            src = u;
            dst = v;
            gain = delta;
            type = kind;
        }
    }
};

class Likelihood {
public:
    Likelihood(const CltGenGenotypeMat &genos, const Tree &tree)
        : sites(genos.GetNumSites()), q(tree.size(), sites), down(tree.size(), sites),
          outside(tree.size(), sites), trial(tree.size(), sites), base(0.0), gain(0.0)
    {
        for (int v : tree.order) {
            if (!tree.leaf(v)) continue;
            for (int s = 0; s < sites; ++s) {
                double p = genos.GetGenotypeProbAllele0At(tree.label[v], s);
                p = std::max(1e-5, std::min(1.0 - 1e-5, p));
                base += std::log(p);
                trial[v][s] = q[v][s] = std::log((1.0 - p) / p);
            }
        }
        refresh(tree);
    }

    void refresh(const Tree &tree) {
        for (int v : tree.order) {
            if (tree.leaf(v)) {
                for (int s = 0; s < sites; ++s) down[v][s] = std::max(0.0, q[v][s]);
            } else {
                int l = tree.left[v], r = tree.right[v];
                for (int s = 0; s < sites; ++s) {
                    q[v][s] = q[l][s] + q[r][s];
                    down[v][s] = std::max(q[v][s], std::max(down[l][s], down[r][s]));
                }
            }
        }
        gain = std::accumulate(down[tree.root], down[tree.root] + sites, 0.0);
        std::fill(outside[tree.root], outside[tree.root] + sites, 0.0);
        for (auto it = tree.order.rbegin(); it != tree.order.rend(); ++it) {
            int v = *it;
            if (v == tree.root) continue;
            int p = tree.parent[v], b = tree.sibling(v);
            for (int s = 0; s < sites; ++s) {
                outside[v][s] = std::max(q[p][s], std::max(outside[p][s], down[b][s]));
            }
        }
    }

    // Recheck shortlisted moves against the current tree after other moves
    // have been accepted. The same fixed leaf odds certify every acceptance.
    double trialGain(const Tree &candidate) {
        std::vector<double> best(sites, 0.0);
        for (int v : candidate.order) {
            if (candidate.leaf(v)) {
                for (int s = 0; s < sites; ++s) best[s] = std::max(best[s], trial[v][s]);
            } else {
                int l = candidate.left[v], r = candidate.right[v];
                for (int s = 0; s < sites; ++s) {
                    trial[v][s] = trial[l][s] + trial[r][s];
                    best[s] = std::max(best[s], trial[v][s]);
                }
            }
        }
        return std::accumulate(best.begin(), best.end(), 0.0);
    }

    Move nni(const Tree &tree, int x) const {
        Move best;
        int p = tree.parent[x];
        if (p < 0 || p == tree.root) return best;
        int g = tree.parent[p], b = tree.sibling(x), u = tree.sibling(p);
        double delta = 0.0;
        #pragma omp simd reduction(+:delta)
        for (int s = 0; s < sites; ++s) {
            double fixed = std::max(outside[g][s], q[g][s]);
            fixed = std::max(fixed, std::max(down[x][s], std::max(down[b][s], down[u][s])));
            delta += std::max(fixed, q[x][s] + q[u][s]) - down[tree.root][s];
        }
        best.consider(x, u, delta);
        return best;
    }

    void writeCalls(const Tree &tree, const std::string &path) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Cannot open genotype output " + path);
        std::vector<int> calls((tree.size() + 1) / 2);
        for (int s = 0; s < sites; ++s) {
            double best = 0.0;
            int winner = -1;
            for (int v : tree.order) {
                if (q[v][s] > best) {
                    winner = v;
                    best = q[v][s];
                }
            }
            std::fill(calls.begin(), calls.end(), 0);
            if (winner >= 0) tree.mark(winner, calls);
            out << "Site " << s + 1 << '\t';
            for (size_t c = 0; c < calls.size(); ++c) out << (c ? " " : "") << calls[c];
            out << '\n';
        }
        if (!out) throw std::runtime_error("Cannot write genotype output " + path);
    }

    int sites;
    Table q, down, outside, trial;
    double base, gain;
};

class Neighborhood {
public:
    Neighborhood(const Tree &tree, const Likelihood &lk)
        : original(tree), lk(lk), reduced(tree), changedQ(tree.size(), lk.sites),
          changedDown(tree.size(), lk.sites), path(tree.size(), lk.sites),
          side(tree.size(), lk.sites), sums(tree.size()), maxima(tree.size())
    {}

    Move spr(int x) {
        Move best;
        if (x == original.root) return best;
        reduced = original;
        int p = original.parent[x], oldSibling = original.sibling(x);
        reduced.cut(x);
        for (int v = 0; v < original.size(); ++v) {
            sums[v] = lk.q[v];
            maxima[v] = lk.down[v];
        }
        for (int v = original.parent[p]; v >= 0; v = reduced.parent[v]) {
            int l = reduced.left[v], r = reduced.right[v];
            double *q = changedQ[v], *down = changedDown[v];
            const double *ql = sums[l], *qr = sums[r], *dl = maxima[l], *dr = maxima[r];
            for (int s = 0; s < lk.sites; ++s) {
                q[s] = ql[s] + qr[s];
                down[s] = std::max(q[s], std::max(dl[s], dr[s]));
            }
            sums[v] = q;
            maxima[v] = down;
        }
        int root = reduced.root;
        std::copy(lk.down[x], lk.down[x] + lk.sites, side[root]);
        std::copy(sums[root], sums[root] + lk.sites, path[root]);
        scanSpr(root, x, oldSibling, best);
        return best;
    }

    Move reroot(int root) {
        Move best;
        if (original.leaf(root)) return best;
        std::copy(lk.outside[root], lk.outside[root] + lk.sites, side[root]);
        for (int child : {original.left[root], original.right[root]}) {
            int other = original.sibling(child);
            for (int s = 0; s < lk.sites; ++s) {
                path[child][s] = std::max(qRoot(root, s), std::max(side[root][s], lk.down[other][s]));
            }
            scanReroot(root, child, best);
        }
        return best;
    }

private:
    double qRoot(int root, int site) const { return lk.q[root][site]; }

    // Insertion above v changes exactly the path to the reduced root. All
    // those clade scores shift by Q(x); the original clade at v survives.
    void scanSpr(int v, int x, int oldSibling, Move &best) {
        const double *pv = path[v], *sv = side[v], *dv = maxima[v];
        const double *qx = lk.q[x], *current = lk.down[original.root];
        if (v != oldSibling) {
            double delta = 0.0;
            #pragma omp simd reduction(+:delta)
            for (int s = 0; s < lk.sites; ++s) {
                delta += std::max(pv[s] + qx[s], std::max(sv[s], dv[s])) - current[s];
            }
            best.consider(x, v, delta);
        }
        if (reduced.leaf(v)) return;
        for (int child : {reduced.left[v], reduced.right[v]}) {
            const double *q = sums[child], *d = maxima[reduced.sibling(child)];
            double *pc = path[child], *sc = side[child];
            for (int s = 0; s < lk.sites; ++s) {
                pc[s] = std::max(pv[s], q[s]);
                sc[s] = std::max(sv[s], d[s]);
            }
            scanSpr(child, x, oldSibling, best);
        }
    }

    // Each edge reversed inside root replaces a path clade by its complement
    // within root. Off-path descendant clades and clades outside root survive.
    void scanReroot(int root, int v, Move &best) {
        if (original.leaf(v)) return;
        const double *qr = lk.q[root], *previous = path[v], *current = lk.down[original.root];
        for (int child : {original.left[v], original.right[v]}) {
            const double *q = lk.q[child], *other = lk.down[original.sibling(child)], *d = lk.down[child];
            double *pc = path[child];
            double delta = 0.0;
            #pragma omp simd reduction(+:delta)
            for (int s = 0; s < lk.sites; ++s) {
                pc[s] = std::max(qr[s] - q[s], std::max(previous[s], other[s]));
                delta += std::max(pc[s], d[s]) - current[s];
            }
            best.consider(root, child, delta, REROOT);
            scanReroot(root, child, best);
        }
    }

    const Tree &original;
    const Likelihood &lk;
    Tree reduced;
    Table changedQ, changedDown, path, side;
    std::vector<const double *> sums, maxima;
};

enum SearchMode { Nni, Spr, Reroot };

std::vector<Move> findMoves(const Tree &tree, const Likelihood &lk, SearchMode mode, int threads)
{
    std::vector<Move> proposals(tree.size());
    auto worker = [&](int start, int count) {
        if (mode == Nni) {
            for (int v = start; v < tree.size(); v += count) proposals[v] = lk.nni(tree, v);
        } else {
            Neighborhood scan(tree, lk);
            // Split start nodes deterministically across workers.
            for (int i = start; i < tree.size(); i += count) {
                int v = tree.order[tree.size() - 1 - i];
                proposals[v] = mode == Spr ? scan.spr(v) : scan.reroot(v);
            }
        }
    };
    int count = std::max(1, std::min(threads, tree.size()));
    std::vector<std::thread> workers;
    for (int i = 1; i < count; ++i) workers.emplace_back(worker, i, count);
    worker(0, count);
    for (auto &w : workers) w.join();
    proposals.erase(std::remove_if(proposals.begin(), proposals.end(),
                                  [](const Move &m) { return m.src < 0; }), proposals.end());
    std::stable_sort(proposals.begin(), proposals.end(),
                     [](const Move &a, const Move &b) { return a.gain > b.gain; });
    return proposals;
}

int improve(Tree &tree, Likelihood &lk, SearchMode mode, int threads, int budget)
{
    auto proposals = findMoves(tree, lk, mode, threads);
    int accepted = 0, checked = 0;
    const int shortlist = 48;
    double score = lk.gain;
    for (const auto &move : proposals) {
        if (accepted == budget || checked >= shortlist) break;
        if (mode == Nni && (tree.parent[move.src] < 0 || tree.parent[move.src] == tree.root ||
                            tree.sibling(tree.parent[move.src]) != move.dst)) continue;
        Tree candidate = tree;
        if (move.type == REROOT) {
            if (!tree.canReroot(move.src, move.dst)) continue;
            // Reuse the marginal-tree operation in its indexed form below.
            candidate.reroot(move.src, move.dst);
        } else {
            if (!tree.canRegraft(move.src, move.dst)) continue;
            candidate.regraft(move.src, move.dst);
        }
        ++checked;
        double next = lk.trialGain(candidate);
        if (next > score + minGain) {
            tree = std::move(candidate);
            score = next;
            ++accepted;
        }
    }
    if (accepted) lk.refresh(tree);
    return accepted;
}

MarginalTree parseTree(const CltGenGenotypeMat &genos, const std::string &nwk)
{
    MarginalTree tree;
    ReadinMarginalTreesNewickWLenString(nwk, genos.GetNumHaps(), tree);
    tree.RearrangeParIncOrder();
    tree.BuildDescendantInfo();
    return tree;
}
} // namespace

CltSearchResult SearchCltTree(const CltGenGenotypeMat &genos, const std::string &initial,
                            bool njOnly, bool spr, bool reroot, int maxIters, int threads,
                            const std::vector<std::string> &names, const std::string &callsPath)
{
    Tree tree(parseTree(genos, initial));
    Likelihood lk(genos, tree);
    int iterations = 0;
    if (!njOnly && reroot && maxIters > 0) {
        iterations += improve(tree, lk, Reroot, threads, maxIters);
    }
    while (!njOnly && iterations < maxIters) {
        int nni = improve(tree, lk, Nni, threads, maxIters - iterations);
        iterations += nni;
        if (nni) continue;
        if (iterations == maxIters) break;
        int wide = spr ? improve(tree, lk, Spr, threads, maxIters - iterations) : 0;
        iterations += wide;
        if (wide) continue;
        int roots = reroot ? improve(tree, lk, Reroot, threads, maxIters - iterations) : 0;
        if (!roots) break;
        iterations += roots;
    }
    if (!callsPath.empty()) lk.writeCalls(tree, callsPath);
    return {tree.newick(tree.root, names) + ";", lk.base + lk.gain};
}

CltFastSPRLocalSearchLoop::CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genos,
                                                   const std::string &initial)
    : genosInput(genos), strTreeInit(initial) {}

double CltFastSPRLocalSearchLoop::FindOpt(std::string &tree)
{
    auto result = SearchCltTree(genosInput, strTreeInit, false, true, false, maxIters, numThreads);
    tree = result.newick.substr(0, result.newick.size() - 1);
    return result.logLikelihood;
}

CltFastNNILocalSearch::CltFastNNILocalSearch(const CltGenGenotypeMat &genos,
                                           const std::string &initial, int threads)
    : genosInput(genos), strTreeInit(initial), numThreads(threads) {}

double CltFastNNILocalSearch::CalcCurrMaxProb(std::string &tree) const
{
    auto result = SearchCltTree(genosInput, strTreeInit, false, false, false, 1, numThreads);
    tree = result.newick.substr(0, result.newick.size() - 1);
    return result.logLikelihood;
}

CltFastRerootLocalSearch::CltFastRerootLocalSearch(const CltGenGenotypeMat &genos,
                                                 const std::string &initial, int threads)
    : genosInput(genos), mtree(parseTree(genos, initial)), numThreads(threads) {}

void CltFastRerootLocalSearch::SetInitTree(const MarginalTree &tree) { mtree = tree; }
void CltFastRerootLocalSearch::GetCurrTree(MarginalTree &tree) const { tree = mtree; }
int CltFastRerootLocalSearch::GetNumSites() const { return genosInput.GetNumSites(); }
int CltFastRerootLocalSearch::GetNumCells() const { return genosInput.GetNumHaps(); }

double CltFastRerootLocalSearch::CalcCurrMaxProb() const
{
    Tree tree(mtree);
    Likelihood lk(genosInput, tree);
    return lk.base + lk.gain;
}

double CltFastRerootLocalSearch::GetOptSubtreeReroot(int &target, int &root)
{
    Tree tree(mtree);
    Likelihood lk(genosInput, tree);
    auto moves = findMoves(tree, lk, Reroot, numThreads);
    if (moves.empty()) {
        root = target = -1;
        return lk.base + lk.gain;
    }
    root = moves.front().src;
    target = moves.front().dst;
    return lk.base + lk.gain + moves.front().gain;
}
EOF
cat > src/CltLocalSearch.hpp <<'EOF'
#ifndef CltLocalSearch_hpp
#define CltLocalSearch_hpp

#include <string>
#include <vector>
#include "MarginalTree.h"

class CltGenGenotypeMat;

struct CltSearchResult {
    std::string newick;
    double logLikelihood;
};

CltSearchResult SearchCltTree(const CltGenGenotypeMat &genos, const std::string &initial,
                            bool njOnly, bool spr, bool reroot, int maxIters, int threads,
                            const std::vector<std::string> &names = {},
                            const std::string &callsPath = {});

class CltFastSPRLocalSearchLoop {
public:
    CltFastSPRLocalSearchLoop(const CltGenGenotypeMat &genos, const std::string &initial);
    double FindOpt(std::string &tree);
    void SetNumThreads(int t) { numThreads = t; }
    void SetHeuristicMode(bool, double, int) {}
    void SetVerbose(bool) {}
    void SetMaxNumIters(int iters) { maxIters = iters; }

private:
    const CltGenGenotypeMat &genosInput;
    std::string strTreeInit;
    int maxIters = 1000;
    int numThreads = 1;
};

class CltFastNNILocalSearch {
public:
    CltFastNNILocalSearch(const CltGenGenotypeMat &genos, const std::string &initial, int threads);
    double CalcCurrMaxProb(std::string &tree) const;
    void SetNumThreads(int t) { numThreads = t; }

private:
    const CltGenGenotypeMat &genosInput;
    std::string strTreeInit;
    int numThreads;
};

class CltFastRerootLocalSearch {
public:
    CltFastRerootLocalSearch(const CltGenGenotypeMat &genos, const std::string &initial, int threads);
    void SetNumThreads(int t) { numThreads = t; }
    void SetInitTree(const MarginalTree &tree);
    double CalcCurrMaxProb() const;
    void GetCurrTree(MarginalTree &tree) const;
    double GetOptSubtreeReroot(int &target, int &root);
    int GetNumSites() const;
    int GetNumCells() const;

private:
    const CltGenGenotypeMat &genosInput;
    MarginalTree mtree;
    int numThreads;
};

#endif
EOF
sed -i 's/-O3 -std=c++11 -Wall/-O3 -std=c++11 -Wall -fopenmp-simd -MMD -MP/;s/rm -f \*.o clt_engine/rm -f *.o *.d clt_engine/' src/Makefile
printf '\n-include $(OBJS:.o=.d)\n' >> src/Makefile

# item_22
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.cpp'); s=p.read_text()
start=s.index('        int child = dst, v = parent[dst]')
end=s.index('        rebuildOrder();',start)
s=s[:start]+'''        std::vector<int> spine;
        for (int v = parent[dst]; v != src; v = parent[v]) spine.push_back(v);
        int other = sibling(spine.back());
        for (size_t i = 0; i < spine.size(); ++i) {
            int previous = i == 0 ? dst : spine[i - 1];
            int next = i + 1 < spine.size() ? spine[i + 1] : other;
            replaceChild(spine[i], previous, next);
        }
        left[src] = dst;
        right[src] = spine.front();
        parent[spine.front()] = src;
        parent[dst] = src;
'''+s[end:]
s=s.replace('qRoot(root, s)', 'lk.q[root][s]').replace('    double qRoot(int root, int site) const { return lk.q[root][site]; }\n\n','')
s=s.replace('            // Reuse the marginal-tree operation in its indexed form below.\n','')
p.write_text(s)

p=Path('src/main.cpp'); s=p.read_text().replace('#include <fstream>','#include <fstream>\n#include <iomanip>\n#include <memory>').replace('#include "CltGenotype.hpp"','#include "CltGenotype.hpp"\n#include "CltLocalSearch.hpp"')
s=s.replace('    CltGenGenotypeMat *pMatInput = ReadsInput( filename );\n    string filenameUse', '    std::unique_ptr<CltGenGenotypeMat> input(ReadsInput(filename));\n    CltGenGenotypeMat *pMatInput = input.get();\n    string filenameUse')
s=s.replace('            treeNJ = pMatInput->ConsNJTreeZeroRoot();','            treeNJ = numSCs == 1 ? "1" : pMatInput->ConsNJTreeZeroRoot();')
start=s.index('        if( fVerbose )\n        {\n            cout << "Initial tree from noisy genotypes: "')
end=s.index('        //CltInfPerfPhyTest();',start)
s=s[:start]+'''        if (numThreads < 1 || maxNumIters < 1) {
            throw std::runtime_error("Thread and iteration counts must be positive");
        }
        if (fNJOnly || (numDoublets == 0 && !fOutPPEdgeLabel && !fOptBrLen)) {
            if (fVerbose) {
                auto initial = SearchCltTree(*pMatInput, treeNJ, true, false, false, 0,
                                             numThreads, listCellNames);
                cout << "Initial tree from noisy genotypes: " << initial.newick << endl;
            }
            auto result = SearchCltTree(*pMatInput, treeNJ, fNJOnly, fSPR, fReroot,
                                       maxNumIters, numThreads, listCellNames,
                                       fVerbose ? filenameUse + ".genos.imp" : "");
            if (fVerbose) {
                cout << std::setprecision(15) << "Maximum log-likelihood: " << result.logLikelihood << endl;
                cout << "Constructed single cell phylogeny: " << result.newick << endl;
            }
            return;
        }

'''+s[end:]
s=s.replace('    delete pMatInput;\n','').replace('    TestCode(argv[ fileInArgIndex ]);','''    try {
        TestCode(argv[fileInArgIndex]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }''')
p.write_text(s)

p=Path('src/CltGenotype.cpp'); s=p.read_text()
start=s.index('std::string CltGenGenotypeMat :: ConsNJTreeZeroRoot(')
block='''        //
        double d = 0.0;
        for( int s=0; s<GetNumSites(); ++s )
        {
            if(GetGenotypeAt(i, s) != 0 )
            {
                d += 1.0;
            }
        }
        d = d/GetNumSites();
        dist.SetDistance(i, GetNumHaps(), d);'''
replacement='''        dist.SetDistance(i, GetNumHaps(), CalcHammingDistBetwHaps2(i, -1));'''
assert s.count(block)==2
s=s.replace(block,replacement)
start=s.index('double CltGenGenotypeMat :: CalcHammingDistBetwHaps2(')
end=s.index('void CltGenGenotypeMat :: ConsCompatMap',start)
s=s[:start]+'''double CltGenGenotypeMat :: CalcHammingDistBetwHaps2(int h1, int h2) const
{
    // Use comparable observations only. A negative second index denotes the
    // all-reference outgroup, which is observed at every site.
    double mismatch = 0.0, marginal1 = 0.0, marginal2 = 0.0;
    int overlap = 0, observed1 = 0, observed2 = 0;
    for (int s = 0; s < GetNumSites(); ++s) {
        double p = GetGenotypeProbAllele0At(h1, s);
        double q = h2 < 0 ? 1.0 : GetGenotypeProbAllele0At(h2, s);
        if (p != 0.5) {
            marginal1 += 1.0 - p;
            ++observed1;
        }
        if (q != 0.5) {
            marginal2 += 1.0 - q;
            ++observed2;
        }
        if (p != 0.5 && q != 0.5) {
            mismatch += p * (1.0 - q) + (1.0 - p) * q;
            ++overlap;
        }
    }
    if (overlap) return mismatch / overlap;
    double a = observed1 ? marginal1 / observed1 : 0.5;
    double b = observed2 ? marginal2 / observed2 : 0.5;
    return a * (1.0 - b) + (1.0 - a) * b;
}

'''+s[end:]
s=s.replace('    infile >> prob0;\n    return true;', '''    if (!(infile >> prob0) || !std::isfinite(prob0)) {
        throw std::runtime_error("Invalid or missing HAPLOID probability");
    }
    prob0 = std::max(1e-5, std::min(1.0 - 1e-5, prob0));
    return true;''',1)
p.write_text(s)
PY
# item_29
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.cpp');s=p.read_text()
where='    explicit Tree(const MarginalTree &tree)'
s=s.replace(where, '    Tree() : parent(1, -1), left(parent), right(parent), label(1, 0), order(1, 0), root(0) {}\n\n'+where)
s=s.replace('    Tree tree(parseTree(genos, initial));','    Tree tree = genos.GetNumHaps() == 1 ? Tree() : Tree(parseTree(genos, initial));')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/engine.py'); s=p.read_text().replace('import sys\n','').replace('import uuid\n','import uuid\nimport tempfile\nfrom pathlib import Path\n')
start=s.index('    def infer(self, gp, init_nwk=None, verbose=False):')
end=s.index('\n\ndef evaluate',start)
s=s[:start]+'''    def infer_matrix(self, probs0, init_nwk=None, verbose=False):
        """Return the indexed Newick, native genotype calls and native likelihood."""
        with tempfile.TemporaryDirectory(prefix="clt-") as directory:
            input_path = self.write_matrix(probs0, str(Path(directory) / "probabilities.txt"))
            init_path = None
            if init_nwk is not None:
                init_path = Path(directory) / "initial.nwk"
                init_path.write_text(init_nwk + "\\n", encoding="utf-8")
            cmd = self.build_cmd(input_path, init_tree_path=init_path)
            if "-v" not in cmd:
                cmd.insert(1, "-v")
            proc = sp.run(cmd, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"clt_engine failed ({proc.returncode}):\\n{proc.stdout}{proc.stderr}")
            if verbose:
                print(proc.stdout, end="")
            fields = dict(line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line)
            nwk = fields["Constructed single cell phylogeny"].rstrip(";") + ";"
            score = float(fields["Maximum log-likelihood"])
            with open(input_path + ".genos.imp", encoding="utf-8") as calls:
                rows = [np.fromstring(line.split("\\t", 1)[1], dtype=np.int8, sep=" ")
                        for line in calls]
            genotypes = np.stack(rows)
            if genotypes.shape != probs0.shape:
                raise RuntimeError("clt_engine returned an invalid genotype matrix shape")
            return nwk, genotypes, score

    def infer(self, gp, init_nwk=None, verbose=False):
        cell_names = gp.cell_names
        if init_nwk is not None:
            inv_map = {nm: str(i + 1) for i, nm in enumerate(cell_names)}
            init_nwk = relabel(from_newick(init_nwk), name_map=inv_map).output()
        nwk, calls, native_score = self.infer_matrix(gp.probs, init_nwk, verbose)
        tree = relabel(from_newick(nwk),
                       name_map={str(i + 1): name for i, name in enumerate(cell_names)})
        for row, site in zip(calls, gp.site_names):
            if row.any():
                leaves = [tree[node] for node in tree.get_leaves() if
                          row[cell_names.index(tree[node].name)]]
                clade = next(node for node in [leaves[0], *leaves[0].get_ancestors()]
                             if set(node.get_leaves()) == set(leaves))
                clade.add_mutation(site)
        return tree, pd.DataFrame(calls, index=gp.site_names, columns=cell_names), native_score
'''+s[end:]
# Keep the established infer return contract, including mutation annotations and full precision.
start=s.index('        nwk, calls, native_score = ')
end=s.index('\n\ndef evaluate',start)
s=s[:start]+'''        nwk, _, _ = self.infer_matrix(gp.probs, init_nwk, verbose)
        tree = relabel(from_newick(nwk),
                       name_map={str(i + 1): name for i, name in enumerate(cell_names)})
        imp_geno, ml, tree = evaluate(gp, tree.output(), return_tree=True)
        return tree, imp_geno, ml
'''+s[end:]
s=s.replace('            for i in range(nsite):\n                out.write(" ".join(f"{probs_c[i, j]:.6f}" for j in range(ncell)) + "\\n")','            np.savetxt(out, probs_c, fmt="%.10f")').replace('        nsite, ncell = probs0.shape\n','')
p.write_text(s)
PY
# item_31
python3 - <<'PY'
import importlib.util
print(importlib.util.find_spec('threadpoolctl'))
PY
cat > clt_infer/read_model.py <<'EOF'
"""Read likelihoods for wild-type, heterozygous and mixed-cell barcodes."""

import numpy as np
from scipy.special import betaln, expit, logsumexp


def _binomial(ref, alt, fraction):
    return ref * np.log1p(-fraction) + alt * np.log(fraction)


def _beta_binomial(ref, alt, fraction, concentration):
    a = fraction * concentration
    b = (1.0 - fraction) * concentration
    # The binomial coefficient is common to all states at an observation.
    return betaln(alt + a, ref + b) - betaln(a, b)


class ReadLikelihood:
    """Empirical Bayes calibration with soft or tree-imputed genotype states."""

    concentrations = np.array([0.65, 0.95, 1.4, 2.1, 3.2, 5.0, 9.0, 18.0, 45.0, 150.0, 1000.0])

    def __init__(self, ref, alt):
        self.ref = np.asarray(ref, dtype=np.float64)
        self.alt = np.asarray(alt, dtype=np.float64)
        self.depth = self.ref + self.alt
        self.observed = self.depth > 0
        m, n = self.depth.shape
        self.background = np.full((m, 1), 0.012)
        self.dropout = np.full(n, 0.24)
        self.rho = np.full(n, 8.0)
        self.balance = np.full((m, n), 0.5)
        self.prevalence = np.full((m, 1), 0.15)
        self._het_grid = None

    def _components(self, background=None):
        e = self.background if background is None else background
        wild = _binomial(self.ref, self.alt, e)
        flipped = _binomial(self.alt, self.ref, e)
        low_error = _binomial(self.alt, self.ref, np.minimum(e, 0.025))
        alternate = np.logaddexp(flipped + np.log(0.80), low_error + np.log(0.20))
        hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)
        return wild, alternate, hetero

    def _mixture(self, wild, alternate, hetero):
        half_dropout = np.log(self.dropout / 2)
        log_het = np.log1p(-self.dropout)
        return logsumexp([wild + half_dropout, alternate + half_dropout, hetero + log_het], axis=0)

    def _initialize_background(self):
        best = np.full(len(self.background), -np.inf)
        for error in (0.004, 0.010, 0.020, 0.037, 0.062, 0.092, 0.125, 0.16, 0.20, 0.24, 0.28):
            wild, alternate, hetero = self._components(error)
            odds = self._mixture(wild, alternate, hetero) - wild
            p = self.prevalence.copy()
            for _ in range(7):
                posterior = expit(odds + np.log(p) - np.log1p(-p))
                p = ((posterior * self.observed).sum(axis=1, keepdims=True) + 0.25
                     ) / (self.observed.sum(axis=1, keepdims=True) + 1.5)
            fit = (wild + np.logaddexp(np.log1p(-p), np.log(p) + odds)).sum(axis=1)
            fit -= 0.65 * np.log1p(error / 0.012)
            better = fit > best
            best[better] = fit[better]
            self.background[better, 0] = error
            self.prevalence[better] = p[better]

    def _update_concentration(self, weights):
        if self._het_grid is None:
            self._het_grid = np.stack([
                _beta_binomial(self.ref, self.alt, self.balance, rho)
                for rho in self.concentrations
            ])
        scores = np.einsum("ksc,sc->kc", self._het_grid, weights, optimize=False)
        prior_center = np.median(np.log(self.rho))
        scores -= 0.40 * (np.log(self.concentrations[:, None]) - prior_center) ** 2
        # Average neighboring concentrations to avoid jumping between grid points.
        posterior = np.exp(scores - logsumexp(scores, axis=0))
        self.rho = np.exp(np.log(self.concentrations) @ posterior)

    def fit(self, genotype=None, include=None, rounds=8, initialize=False, fit_balance=False):
        if initialize:
            self._initialize_background()
        if include is None:
            include = np.ones(self.depth.shape[1], dtype=bool)
        for iteration in range(rounds):
            wild, alternate, hetero = self._components()
            mutant = self._mixture(wild, alternate, hetero)
            if genotype is None:
                odds = mutant - wild + np.log(self.prevalence) - np.log1p(-self.prevalence)
                state = expit(odds)
            else:
                state = genotype
            alt_state = state * self.observed
            self.prevalence = ((alt_state[:, include].sum(axis=1, keepdims=True) + 0.25)
                               / (self.observed[:, include].sum(axis=1, keepdims=True) + 1.5))
            ref_dropout = alt_state * np.exp(wild + np.log(self.dropout / 2) - mutant)
            alt_dropout = alt_state * np.exp(alternate + np.log(self.dropout / 2) - mutant)
            retained = alt_state * np.exp(hetero + np.log1p(-self.dropout) - mutant)
            wt = self.observed * (1.0 - state) + ref_dropout
            # Reference observations and reference-only dropouts identify the
            # background. Downweight the flipped observations at noisy sites.
            flipped = alt_dropout * (0.35 + 0.45 * (self.background < 0.04))
            numerator = (wt[:, include] * self.alt[:, include]
                         + flipped[:, include] * self.ref[:, include]).sum(axis=1, keepdims=True)
            denominator = ((wt[:, include] + flipped[:, include]) * self.depth[:, include]
                           ).sum(axis=1, keepdims=True)
            background_prior = np.clip(np.median(self.background), 0.004, 0.025)
            self.background = np.clip((numerator + 22 * background_prior) / (denominator + 22),
                                      0.001, 0.30)
            dropout_prior = np.clip(np.median(self.dropout[include]), 0.10, 0.55)
            self.dropout = np.clip(((ref_dropout + alt_dropout).sum(axis=0) + 7 * dropout_prior)
                                   / (alt_state.sum(axis=0) + 7), 0.015, 0.90)
            if fit_balance and iteration in (1, 4):
                self._update_balance(retained, include)
            self._update_concentration(retained)

    def _update_balance(self, retained, include):
        # Each well-covered observation contributes at most one unit of
        # information under WGA overdispersion.
        weight = retained * self.depth / (self.depth + 5.0)
        fraction = self.alt / np.maximum(self.depth, 1)
        centered = weight * (fraction - 0.5)
        by_cell = centered.sum(axis=0) / (weight.sum(axis=0) + 7)
        residual = centered - weight * by_cell
        by_site = residual[:, include].sum(axis=1, keepdims=True) / (
            weight[:, include].sum(axis=1, keepdims=True) + 14)
        self.balance = np.clip(0.5 + by_cell + by_site, 0.24, 0.73)
        self._het_grid = None

    def likelihoods(self):
        wild, alternate, hetero = self._components()
        return wild, self._mixture(wild, alternate, hetero)

    def log_odds(self):
        wild, mutant = self.likelihoods()
        return np.where(self.observed, mutant - wild, 0.0)

    def doublet_odds(self, dropout, concentration):
        """Marginalize over the surviving reference and alternate chromosomes."""
        wild = self._components()[0]
        results = []
        for dosage in (1, 2):
            alt_copies, ref_copies = dosage, 4 - dosage
            terms = []
            for a in range(alt_copies + 1):
                for r in range(ref_copies + 1):
                    if a + r == 0:
                        continue
                    from math import comb
                    weight = (comb(alt_copies, a) * comb(ref_copies, r)
                              * (1 - dropout) ** (a + r) * dropout ** (4 - a - r))
                    if a == 0:
                        ll = wild
                    elif r == 0:
                        ll = _binomial(self.alt, self.ref, self.background)
                    else:
                        ll = _beta_binomial(self.ref, self.alt, a / (a + r), concentration)
                    terms.append(ll + np.log(weight / (1 - dropout ** 4)))
            results.append(np.where(self.observed, logsumexp(terms, axis=0) - wild, 0.0))
        return results
EOF
# item_34
sed -i '/^import numpy as np/i from math import comb\n' clt_infer/read_model.py
sed -i '/^                    from math import comb$/d' clt_infer/read_model.py
cat > clt_infer/doublets.py <<'EOF'
"""Compare singlet genotypes to parental mixtures at allele dosage 0, 1 and 2."""

import numpy as np


def _parent_pairs(genotypes):
    # Equivalent genotypes need one representative for detection. Keep all
    # representatives tied to their input indices for deterministic output.
    profiles, representatives = np.unique(genotypes.T, axis=0, return_index=True)
    a, b = np.triu_indices(len(profiles), 1)
    return profiles, representatives[a], representatives[b], a, b


def score_doublets(model, genotypes, singlets, *, detect):
    """Return barcode -> best distinct parental pair, using global column indices."""
    m, n = genotypes.shape
    if len(singlets) < 2:
        return {}
    profile, first, second, a, b = _parent_pairs(genotypes[:, singlets])
    first, second = singlets[first], singlets[second]
    if not len(a):
        return {}

    targets = np.arange(n) if detect else np.setdiff1d(np.arange(n), singlets)
    if not len(targets):
        return {}

    odds = model.log_odds()
    if detect:
        # Exclude mutations whose entire positive evidence comes from the
        # barcode being tested. They carry no information about its parents.
        positive = (genotypes[:, singlets] > 0) & (odds[:, singlets] > 1.2)
        outside_support = positive.sum(axis=1, keepdims=True) - positive
        usable = outside_support > 0 if len(singlets) == n else np.broadcast_to(
            positive.any(axis=1, keepdims=True), (m, n))
        weights = usable[:, targets]
    else:
        weights = np.ones((m, len(targets)), dtype=bool)
    reference = (odds[:, targets] * weights).astype(np.float32)
    single = np.maximum(0.0, np.max(profile.astype(np.float32) @ reference, axis=0))
    evidence = ((odds[:, targets] > 1.4) & weights).astype(np.float32)

    # Fit a small nuisance grid. The dosage model is shared across pairs, so
    # all pairs for a barcode can be scored with dense matrix products.
    cohort_rho = np.median(model.rho[singlets])
    settings = [(0.10, max(3.0, cohort_rho)), (0.29, np.clip(cohort_rho, 4.0, 35.0)),
                (0.47, np.clip(cohort_rho, 2.0, 15.0))]
    dosage_odds = []
    for dropout, rho in settings:
        one, two = model.doublet_odds(dropout, rho)
        dosage_odds.append((one[:, targets] * weights, two[:, targets] * weights))
    dosage_odds = np.concatenate(
        [np.concatenate(states, axis=1) for states in dosage_odds], axis=1
    ).astype(np.float32)

    best = np.full(len(targets), -np.inf)
    best_pair = np.zeros(len(targets), dtype=np.int64)
    for start in range(0, len(a), 768):
        stop = min(len(a), start + 768)
        left, right = profile[a[start:stop]], profile[b[start:stop]]
        shared = (left & right).astype(np.float32)
        exclusive = (left ^ right).astype(np.float32)
        score = np.full((stop - start, len(targets)), -np.inf, dtype=np.float32)
        for k in range(len(settings)):
            at_one = dosage_odds[:, 2 * k * len(targets):(2 * k + 1) * len(targets)]
            at_two = dosage_odds[:, (2 * k + 1) * len(targets):(2 * k + 2) * len(targets)]
            np.maximum(score, exclusive @ at_one + shared @ at_two, out=score)
        if detect:
            # Require positive evidence for both private branches of the
            # proposed parents. A dosage shift on a shared branch is insufficient.
            left_only = (left & ~right.astype(bool)).astype(np.float32)
            right_only = (right & ~left.astype(bool)).astype(np.float32)
            support_left = left_only @ evidence
            support_right = right_only @ evidence
            union_advantage = (exclusive + shared) @ reference - single
            valid = (support_left >= 2) & (support_right >= 2) & (union_advantage > 0.0)
            valid &= ((first[start:stop, None] != targets) & (second[start:stop, None] != targets))
            score = np.where(valid, score - single, -np.inf)
        row = np.argmax(score, axis=0)
        value = score[row, np.arange(len(targets))]
        better = value > best
        best[better] = value[better]
        best_pair[better] = start + row[better]

    if detect:
        # The search includes many pairs and a small dosage parameter grid.
        cutoff = max(8.5, np.log(len(a)) + 2.0)
        selected = np.flatnonzero(best > cutoff)
        return {int(targets[i]): (int(first[best_pair[i]]), int(second[best_pair[i]]))
                for i in selected}

    return {int(target): (int(first[pair]), int(second[pair]))
            for target, pair in zip(targets, best_pair)}
EOF
cat > clt_infer/cli.py <<'EOF'
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .doublets import score_doublets
from .engine import CltEngine
from .read_model import ReadLikelihood
from .treeutils import from_newick


def _label_newick(nwk, names, *, prune=False):
    """Replace numeric native leaves, optionally suppressing pruned ancestors."""
    def render(node):
        if node.is_leaf():
            name = names[int(node.name) - 1]
            if prune:
                return name
            if not name or any(c.isspace() or c in "(),:;[]'" for c in name):
                return "'" + name.replace("'", "''") + "'"
            return name
        children = [value for ch in node.get_children() if (value := render(ch)) is not None]
        if len(children) < 2:
            return next(iter(children), None)
        return "(" + ",".join(children) + ")"

    return render(from_newick(nwk).root) + ";"


def _filter_artifacts(calls, odds, background):
    # Calibrate presence once per site, after maximizing the clade likelihood.
    # A stronger penalty at high-background sites guards against searching
    # many small clades for upward fluctuations in mapping noise.
    strength = np.sum(np.clip(odds, -11.5129, 11.5129) * calls, axis=1)
    threshold = np.where(background[:, 0] > 0.075, np.log1p(calls.shape[1]) + 1.5, 1.5)
    return np.where((strength > threshold)[:, None], calls, 0).astype(np.int8)


def _pipeline(ref, alt, threads):
    model = ReadLikelihood(ref, alt)
    model.fit(initialize=True)
    all_cells = np.arange(ref.shape[1])
    engine_calls = 0

    def infer(cells, initial=None):
        nonlocal engine_calls
        engine_calls += 1
        odds = model.log_odds()[:, cells]
        # Mapping artifacts receive a fitted site background in the read
        # model. Only suppress a site during tree search if even independent
        # mutation assignments cannot establish significant evidence.
        high_background = model.background[:, 0] > 0.075
        weak = np.maximum(0, odds).sum(axis=1) < np.log1p(len(cells)) + 1.5
        probs = expit(-np.where((high_background & weak)[:, None], 0, odds))
        engine = CltEngine(threads=threads, reroot=True)
        nwk, calls, score = engine.infer_matrix(probs, init_nwk=initial)
        return nwk, _filter_artifacts(calls, odds, model.background), score

    nwk, calls, _ = infer(all_cells)
    model.fit(calls, rounds=5, fit_balance=True)
    nwk, calls, score = infer(all_cells, nwk)

    detected = score_doublets(model, calls, all_cells, detect=True)
    singlets = np.array([c for c in all_cells if c not in detected], dtype=int)
    if detected:
        remap = [None] * len(all_cells)
        for i, c in enumerate(singlets, 1):
            remap[c] = str(i)
        warm = _label_newick(nwk, remap, prune=True)
        include = np.isin(all_cells, singlets)
        model.fit(calls, include=include, rounds=5, fit_balance=True)
        nwk, singlet_calls, score = infer(singlets, warm)
        calls[:, singlets] = singlet_calls
        # Use all independent singlet profiles to resolve the final parents.
        parents = score_doublets(model, calls, singlets, detect=False)
        for c in detected:
            a, b = parents.get(c, tuple(singlets[:2]))
            detected[c] = a, b
            calls[:, c] = np.maximum(calls[:, a], calls[:, b])
    return nwk, calls, score, detected, singlets, engine_calls


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    """Infer a rooted singlet phylogeny and joint somatic genotype matrix."""
    # All optimizations use fixed starts and deterministic tie ordering.
    with np.load(input_npz, allow_pickle=False) as data:
        ref, alt = data["ref_counts"], data["alt_counts"]
        cell_names = data["cell_names"].astype(str).tolist()
        site_names = data["site_names"].astype(str).tolist()
    if (ref.shape != alt.shape or ref.shape != (len(site_names), len(cell_names))
            or not ref.size or not np.issubdtype(ref.dtype, np.integer)
            or not np.issubdtype(alt.dtype, np.integer) or np.any(ref < 0) or np.any(alt < 0)
            or len(set(cell_names)) != len(cell_names) or len(set(site_names)) != len(site_names)):
        raise ValueError("Expected nonempty aligned read counts and unique cell and site names")
    if threads < 1:
        raise ValueError("--threads must be positive")

    with threadpool_limits(limits=threads, user_api="blas"):
        nwk, calls, score, detected, singlets, invocations = _pipeline(ref, alt, threads)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tree.nwk").write_text(
        _label_newick(nwk, [cell_names[c] for c in singlets]) + "\n", encoding="utf-8"
    )
    np.save(output / "genotypes.npy", calls)
    metadata = {
        "doublets": [{"cell": cell_names[c], "parent1": cell_names[a], "parent2": cell_names[b]}
                     for c, (a, b) in sorted(detected.items())],
        "singlet_log_likelihood": score,
        "engine_invocations": invocations,
    }
    (output / "doublets.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Single-cell lineage tree and somatic genotype inference pipeline."
    )
    parser.add_argument("--input", required=True, help="Input .npz read-count archive")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
EOF
# item_49
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.cpp')
s=p.read_text().replace('    Tree() : parent(1, -1), left(parent), right(parent), label(1, 0), order(1, 0), root(0) {}','    Tree() : parent(1, -1), left(1, -1), right(1, -1), label(1, 0), order(1, 0), root(0) {}')
p.write_text(s)
PY
# item_60
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/doublets.py')
s=p.read_text().replace('profiles, representatives = np.unique(genotypes.T, axis=0, return_index=True)','profiles, representatives, counts = np.unique(\n        genotypes.T, axis=0, return_index=True, return_counts=True\n    )').replace('return profiles, representatives[a], representatives[b], a, b','return profiles, representatives[a], representatives[b], a, b, counts')
s=s.replace('profile, first, second, a, b = _parent_pairs','profile, first, second, a, b, counts = _parent_pairs')
s=s.replace('targets = np.arange(n) if detect else', 'targets = singlets if detect else')
s=s.replace('        outside_support = positive.sum(axis=1, keepdims=True) - positive\n        usable = outside_support > 0 if len(singlets) == n else np.broadcast_to(\n            positive.any(axis=1, keepdims=True), (m, n))\n        weights = usable[:, targets]', '        weights = (positive.sum(axis=1, keepdims=True) - positive) > 0')
s=s.replace('            valid &= ((first[start:stop, None] != targets) & (second[start:stop, None] != targets))', '''            single_left = counts[a[start:stop], None] == 1
            single_right = counts[b[start:stop], None] == 1
            valid &= ~(single_left & (first[start:stop, None] == targets))
            valid &= ~(single_right & (second[start:stop, None] == targets))''')
s=s.replace('        selected = np.flatnonzero(best > cutoff)','''        selected = np.flatnonzero(best > cutoff)
        if len(selected) > len(singlets) - 2:
            selected = selected[np.argsort(-best[selected], kind="stable")[:len(singlets) - 2]]''')
p.write_text(s)

p=Path('clt_infer/cli.py');s=p.read_text().replace('from scipy.special import expit','from scipy.special import expit, softmax')
start=s.index('def _filter_artifacts')
end=s.index('\n\ndef _pipeline',start)
s=s[:start]+'''def _filter_artifacts(calls, odds, background):
    strength = np.sum(np.clip(odds, -11.5129, 11.5129) * calls, axis=1)
    threshold = np.where(background[:, 0] > 0.075, np.log1p(calls.shape[1]) + 1.5, 1.5)
    return np.where((strength > threshold)[:, None], calls, 0).astype(np.int8)


def _place_mutations(nwk, odds, background):
    """Use evidence from other sites to estimate relative mutation rates on branches."""
    tree = from_newick(nwk)
    branches = []

    def visit(node):
        indicator = np.zeros(odds.shape[1], dtype=np.int8)
        if node.is_leaf():
            indicator[int(node.name) - 1] = 1
        else:
            for child in node.get_children():
                indicator += visit(child)
        if node is not tree.root or node.is_leaf():
            branches.append(indicator)
        return indicator

    visit(tree.root)
    clades = np.array(branches)
    branch_scores = odds @ clades.T
    eligible = np.maximum(0, branch_scores.max(axis=1))
    confidence = expit((eligible - 5.0) / 1.3)
    prior = np.where(clades.sum(axis=1) == 1, 0.6, 1.0)
    mass = prior.copy()
    for _ in range(3):
        allocations = confidence[:, None] * softmax(branch_scores + np.log(mass), axis=1)
        mass = prior + allocations.sum(axis=0)
    # Remove each site's own assignment before using the learned branch rates.
    branch_mass = mass - allocations
    branch_prior = np.log(branch_mass / branch_mass.sum(axis=1, keepdims=True))
    mut_prior = np.interp(background[:, 0], [0.02, 0.08, 0.145, 0.17, 0.27],
                          [3.5, 3.2, 2.0, -2.0, -4.0])
    scores = branch_scores + branch_prior + mut_prior[:, None]
    best = np.argmax(scores, axis=1)
    return np.where((scores[np.arange(len(best)), best] > 0)[:, None], clades[best], 0)
'''+s[end:]
start=s.index('    detected = score_doublets')
end=s.index('    return nwk, calls', start)
s=s[:start]+'''    detected = {}
    singlets = all_cells
    for _ in range(4):
        new = score_doublets(model, calls, singlets, detect=True)
        if not new:
            break
        detected.update(new)
        remaining = np.array([c for c in singlets if c not in new], dtype=int)
        to_index = {c: str(i) for i, c in enumerate(remaining, 1)}
        warm = _label_newick(nwk, [to_index.get(c) for c in singlets], prune=True)
        singlets = remaining
        include = np.isin(all_cells, singlets)
        model.fit(calls, include=include, rounds=5, fit_balance=True)
        nwk, calls[:, singlets], score = infer(singlets, warm)
    odds = model.log_odds()
    calls[:, singlets] = _place_mutations(nwk, odds[:, singlets], model.background)
    if detected:
        parents = score_doublets(model, calls, singlets, detect=False)
        for c in detected:
            a, b = parents.get(c, tuple(singlets[:2]))
            detected[c] = a, b
            calls[:, c] = np.maximum(calls[:, a], calls[:, b])
'''+s[end:]
p.write_text(s)
PY
# item_63
python3 - <<'PY'
from pathlib import Path
p=Path('src/Makefile')
s=p.read_text().replace('-Wall -fopenmp-simd -MMD','-Wall -MMD')
s=s.replace('%.o: %.cpp','''# Site reductions may reassociate in the neighborhood scan. Every accepted
# move and the final certificate are recomputed in double precision.
CltLocalSearch.o: CFLAGS += -fopenmp-simd -fno-signed-zeros -fno-trapping-math -fassociative-math

%.o: %.cpp''')
p.write_text(s)
PY
# item_68
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.cpp');s=p.read_text()
s=s.replace('outside(tree.size(), sites), trial(tree.size(), sites), base(0.0), gain(0.0)', '''outside(tree.size(), sites), trialQ(tree.size(), sites), trialDown(tree.size(), sites),
          base(0.0), gain(0.0), changed(tree.size())''')
s=s.replace('trial[v][s] = q[v][s] = ', 'q[v][s] = ')
s=s.replace('        std::fill(outside[tree.root], outside[tree.root] + sites, 0.0);','''        updateOutside(tree);
    }

    void updateOutside(const Tree &tree) {
        std::fill(outside[tree.root], outside[tree.root] + sites, 0.0);''',1)
a=s.index('    // Recheck shortlisted moves')
b=s.index('    Move nni(',a)
s=s[:a]+'''    // Recheck each proposal after earlier moves from the same scan. Subtrees
    // with unchanged children reuse both their clade sum and subtree maximum.
    double trialGain(const Tree &current, const Tree &candidate) {
        changedNodes.clear();
        std::fill(changed.begin(), changed.end(), false);
        for (int v : candidate.order) {
            if (candidate.leaf(v)) continue;
            int l = candidate.left[v], r = candidate.right[v];
            if (l == current.left[v] && r == current.right[v] && !changed[l] && !changed[r]) continue;
            const double *ql = changed[l] ? trialQ[l] : q[l];
            const double *qr = changed[r] ? trialQ[r] : q[r];
            const double *dl = changed[l] ? trialDown[l] : down[l];
            const double *dr = changed[r] ? trialDown[r] : down[r];
            double *qv = trialQ[v], *dv = trialDown[v];
            for (int s = 0; s < sites; ++s) {
                qv[s] = ql[s] + qr[s];
                dv[s] = std::max(qv[s], std::max(dl[s], dr[s]));
            }
            changed[v] = true;
            changedNodes.push_back(v);
        }
        int root = candidate.root;
        const double *top = changed[root] ? trialDown[root] : down[root];
        return std::accumulate(top, top + sites, 0.0);
    }

    void accept(double next) {
        for (int v : changedNodes) {
            std::copy(trialQ[v], trialQ[v] + sites, q[v]);
            std::copy(trialDown[v], trialDown[v] + sites, down[v]);
        }
        gain = next;
    }

'''+s[b:]
s=s.replace('    Table q, down, outside, trial;\n    double base, gain;','''    Table q, down, outside, trialQ, trialDown;
    double base, gain;

private:
    std::vector<unsigned char> changed;
    std::vector<int> changedNodes;''')
s=s.replace('enum SearchMode { Nni, Spr, Reroot };','enum SearchMode { Nni, Spr, Reroot, GlobalRoot };')
s=s.replace('    std::vector<Move> proposals(tree.size());','''    if (mode == GlobalRoot) {
        Neighborhood scan(tree, lk);
        Move move = scan.reroot(tree.root);
        return move.src < 0 ? std::vector<Move>() : std::vector<Move>{move};
    }
    std::vector<Move> proposals(tree.size());''',1)
s=s.replace('    int accepted = 0, checked = 0;\n    const int shortlist = 48;\n    double score = lk.gain;','    int accepted = 0;')
s=s.replace('        if (accepted == budget || checked >= shortlist) break;','        if (accepted == budget) break;')
s=s.replace('        ++checked;\n        double next = lk.trialGain(candidate);\n        if (next > score + minGain) {\n            tree = std::move(candidate);\n            score = next;', '        double next = lk.trialGain(tree, candidate);\n        if (next > lk.gain + minGain) {\n            tree = std::move(candidate);\n            lk.accept(next);')
s=s.replace('    if (accepted) lk.refresh(tree);','    if (accepted) lk.updateOutside(tree);')
s=s.replace('iterations += improve(tree, lk, Reroot, threads, maxIters);','iterations += improve(tree, lk, GlobalRoot, threads, maxIters);')
p.write_text(s)
PY
# item_84
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/read_model.py');s=p.read_text()
s=s.replace('from scipy.special import betaln, expit, logsumexp','from scipy.sparse import csr_matrix\nfrom scipy.special import betaln, expit, logsumexp')
s=s.replace('    def _components(self, background=None):','    def _components(self, background=None, hetero=None):')
s=s.replace('        hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)\n        return wild, alternate, hetero','''        if hetero is None:
            hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)
        return wild, alternate, hetero''')
s=s.replace('        best = np.full(len(self.background), -np.inf)','''        best = np.full(len(self.background), -np.inf)
        hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)
        coverage = self.observed.sum(axis=1, keepdims=True)''')
s=s.replace('            wild, alternate, hetero = self._components(error)','            wild, alternate, het = self._components(error, hetero)').replace('            odds = self._mixture(wild, alternate, hetero) - wild','            odds = self._mixture(wild, alternate, het) - wild')
s=s.replace('                p = ((posterior * self.observed).sum(axis=1, keepdims=True) + 0.25\n                     ) / (self.observed.sum(axis=1, keepdims=True) + 1.5)','                p = ((posterior * self.observed).sum(axis=1, keepdims=True) + 0.25) / (coverage + 1.5)')
s=s.replace('        for iteration in range(rounds):','''        neighbors = self._lineage_neighbors(genotype, include) if fit_balance else None
        for iteration in range(rounds):''',1)
s=s.replace('self._update_balance(retained, include)','self._update_balance(retained, include, neighbors)')
s=s.replace('    def _update_balance(self, retained, include):','''    def _lineage_neighbors(self, genotype, include):
        if genotype is None or include.sum() < 4:
            return None
        profiles = genotype.T.astype(np.float32)
        donors = np.flatnonzero(include)
        dosage = profiles.sum(axis=1)
        distance = dosage[:, None] + dosage[donors] - 2 * (profiles @ profiles[donors].T)
        distance[donors, np.arange(len(donors))] = np.inf
        k = min(10, len(donors) - 1)
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
        neighbor_distance = np.take_along_axis(distance, nearest, axis=1)
        scale = np.maximum(neighbor_distance[:, :1], 3.0)
        weights = 1 / (1 + neighbor_distance / scale)
        row = np.repeat(np.arange(len(profiles)), k)
        return csr_matrix((weights.ravel(), (row, donors[nearest.ravel()])),
                          shape=(len(profiles), len(profiles)))

    def _update_balance(self, retained, include, neighbors):''')
s=s.replace('        self.balance = np.clip(0.5 + by_cell + by_site, 0.24, 0.73)','''        mean = 0.5 + by_cell + by_site
        if neighbors is not None:
            # Borrow residual allelic imbalance across nearby singlets only.
            # A clonal imbalance can affect a subset of sites in those cells.
            local_residual = weight * (fraction - mean)
            local_weight = (neighbors @ weight.T).T
            mean += (neighbors @ local_residual.T).T / (local_weight + 2.0)
        self.balance = np.clip(mean, 0.20, 0.78)''')
s=s.replace('        wild = self._components()[0]','        wild = _binomial(self.ref, self.alt, self.background)')
p.write_text(s)
p=Path('clt_infer/cli.py');s=p.read_text()
s=s.replace('import json\n','import json\nfrom contextlib import nullcontext\n')
s=s.replace('from threadpoolctl import threadpool_limits\n','''try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None
''')
s=s.replace('    return np.where((scores[np.arange(len(best)), best] > 0)[:, None], clades[best], 0)','''    row = np.arange(len(best))
    present = (scores[row, best] > 0) & (branch_scores[row, best] > 1.5)
    return np.where(present[:, None], clades[best], 0)''')
s=s.replace('        new = score_doublets(model, calls, singlets, detect=True)','        new = score_doublets(model, calls, singlets, detect=True, contaminated=len(detected) >= 2)')
s=s.replace('    with threadpool_limits(limits=threads, user_api="blas"):', '''    blas = threadpool_limits(limits=threads, user_api="blas") if threadpool_limits else nullcontext()
    with blas:''')
p.write_text(s)
p=Path('clt_infer/doublets.py'); s=p.read_text().replace('def score_doublets(model, genotypes, singlets, *, detect):','def score_doublets(model, genotypes, singlets, *, detect, contaminated=False):')
s=s.replace('        cutoff = max(8.5, np.log(len(a)) + 2.0)','''        # After a cohort has independently established contamination,
        # weak candidates compete against profiles refit without those cells.
        prior_penalty = 0.0 if contaminated else 2.0
        cutoff = max(7.0 if contaminated else 8.5, np.log(len(a)) + prior_penalty)''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.hpp');s=p.read_text().replace('    double logLikelihood;\n','    double logLikelihood;\n    std::string initialNewick;\n',1);p.write_text(s)
p=Path('src/CltLocalSearch.cpp');s=p.read_text()
start=s.index('    int iterations = 0;')
end=s.index('\n}\n\nCltFastSPRLocalSearchLoop',start)
s=s[:start]+'''    std::string initialNewick = tree.newick(tree.root, names) + ";";
    int iterations = 0;
    if (!njOnly && reroot && maxIters > 1) {
        iterations += improve(tree, lk, GlobalRoot, threads, 1);
    }
    while (!njOnly && iterations < maxIters) {
        // Use inexpensive NNI sweeps to warm up SPR when the iteration
        // budget allows it. Even a one-iteration SPR run searches SPR moves.
        int nniBudget = spr ? (maxIters - iterations) / 2 : maxIters - iterations;
        while (nniBudget > 0) {
            int nni = improve(tree, lk, Nni, threads, nniBudget);
            if (!nni) break;
            iterations += nni;
            nniBudget -= nni;
        }
        if (iterations == maxIters) break;
        int wide = spr ? improve(tree, lk, Spr, threads, maxIters - iterations) : 0;
        iterations += wide;
        if (wide) continue;
        int roots = reroot ? improve(tree, lk, Reroot, threads, maxIters - iterations) : 0;
        if (!roots) break;
        iterations += roots;
    }
    if (!callsPath.empty()) lk.writeCalls(tree, callsPath);
    return {tree.newick(tree.root, names) + ";", lk.base + lk.gain, initialNewick};'''+s[end:]
p.write_text(s)
p=Path('src/main.cpp');s=p.read_text()
a=s.index('            if (fVerbose) {\n                auto initial = SearchCltTree')
b=s.index('            auto result = SearchCltTree',a)
s=s[:a]+s[b:]
s=s.replace('            if (fVerbose) {\n                cout << std::setprecision(15)', '            if (fVerbose) {\n                cout << "Initial tree from noisy genotypes: " << result.initialNewick << endl;\n                cout << std::setprecision(15)')
p.write_text(s)
PY
# item_90
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltLocalSearch.cpp')
s=p.read_text()
s=s.replace('    Likelihood(const CltGenGenotypeMat &genos, const Tree &tree)\n        : sites(genos.GetNumSites()),', '''    Likelihood(const CltGenGenotypeMat &genos, const Tree &tree,
               const std::vector<int> *active = nullptr)
        : sites(active ? static_cast<int>(active->size()) : genos.GetNumSites()),''')
s=s.replace('                double p = genos.GetGenotypeProbAllele0At(tree.label[v], s);','''                const int site = active ? (*active)[s] : s;
                double p = genos.GetGenotypeProbAllele0At(tree.label[v], site);''')
s=s.replace('MarginalTree parseTree(const CltGenGenotypeMat &genos, const std::string &nwk)','''std::vector<int> informativeSites(const CltGenGenotypeMat &genos)
{
    std::vector<int> active;
    for (int s = 0; s < genos.GetNumSites(); ++s) {
        bool positive = false, negative = false;
        for (int c = 0; c < genos.GetNumHaps() && !(positive && negative); ++c) {
            double p = genos.GetGenotypeProbAllele0At(c, s);
            positive |= p < 0.5;
            negative |= p > 0.5;
        }
        if (positive && negative) active.push_back(s);
    }
    return active;
}

MarginalTree parseTree(const CltGenGenotypeMat &genos, const std::string &nwk)''')
s=s.replace('    Likelihood lk(genos, tree);\n    std::string initialNewick', '''    // With odds of one sign the all-reference or all-mutant solution
    // is independent of tree topology. Keep those sites in the certificate.
    auto active = informativeSites(genos);
    njOnly |= active.empty();
    Likelihood lk(genos, tree, njOnly ? nullptr : &active);
    std::string initialNewick''',1)
s=s.replace('    if (!callsPath.empty()) lk.writeCalls(tree, callsPath);\n    return {tree.newick(tree.root, names) + ";", lk.base + lk.gain, initialNewick};','''    double likelihood;
    if (lk.sites == genos.GetNumSites()) {
        if (!callsPath.empty()) lk.writeCalls(tree, callsPath);
        likelihood = lk.base + lk.gain;
    } else {
        Likelihood certificate(genos, tree);
        if (!callsPath.empty()) certificate.writeCalls(tree, callsPath);
        likelihood = certificate.base + certificate.gain;
    }
    return {tree.newick(tree.root, names) + ";", likelihood, initialNewick};''')
p.write_text(s)
p=Path('src/main.cpp');s=p.read_text()
s=s.replace("        if(line.length()>0 && line[0] != '/' )", "        size_t start = line.find_first_not_of(\" \\t\\r\");\n        if(start != string::npos && line[start] != '/' )",1)
s=s.replace('''        }
        
        fFirstRow = false;
    }
}

// main input handling code''','''            fFirstRow = false;
        }
    }
}

// main input handling code''')
a=s.index('    while( inFile.eof() == false )\n',s.index('static CltGenGenotypeMat* ReadsInput'))
b=s.index('            if( strKey == "TERNARY" )',a)
s=s[:a]+'''    string header;
    while (std::getline(inFile, header))
    {
        std::istringstream is(header);
        string strKey;
        if (!(is >> strKey) || strKey[0] == '/') continue;
        {
'''+s[b:]
p.write_text(s)
PY
# item_96
python3 - <<'PY'
from pathlib import Path
p=Path('clt_infer/read_model.py')
s=p.read_text().replace('            p = self.prevalence.copy()','            p = np.full_like(self.prevalence, 0.15)')
p.write_text(s)
p=Path('clt_infer/cli.py')
s=p.read_text().replace('from scipy.special import expit, softmax\ntry:', 'from scipy.special import expit, softmax\n\ntry:')
p.write_text(s)
p=Path('clt_infer/doublets.py');s=p.read_text()
s=s.replace('        weights = (positive.sum(axis=1, keepdims=True) - positive) > 0','''        support = positive.sum(axis=1, keepdims=True) - positive
        weights = support > 0''')
s=s.replace('    evidence = ((odds[:, targets] > 1.4) & weights).astype(np.float32)','''    evidence = ((odds[:, targets] > 1.4) & weights).astype(np.float32)
    recurrent = ((odds[:, targets] > 4.0) & (support >= 2)).astype(np.float32) if (
        detect and contaminated
    ) else None''')
s=s.replace('            valid = (support_left >= 2) & (support_right >= 2) & (union_advantage > 0.0)','''            valid = (support_left >= 2) & (support_right >= 2)
            if recurrent is not None:
                # A short branch can have one observed marker at a doublet.
                # Rescue it only with independent recurrence and strong
                # evidence for the other branch.
                valid |= (((left_only @ recurrent >= 1) & (support_right >= 4))
                          | ((right_only @ recurrent >= 1) & (support_left >= 4)))
            valid &= union_advantage > 0.0''')
p.write_text(s)
PY
# item_115
python3 - <<'PY'
from pathlib import Path
p=Path('src/CltGenotype.cpp')
s=p.read_text()
start=s.index('void CltGenGenotypeMat :: Preprocess()')
end=s.index('void CltGenGenotypeMat ::  GetCladesFromCalledGenoes',start)
s=s[:start]+s[start:end].replace('c<GetNumGenos()', 'c<GetNumHaps()')+s[end:]
p.write_text(s)
PY
make -C src clean && make -C src -j2
