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

    Tree() : parent(1, -1), left(1, -1), right(1, -1), label(1, 0), order(1, 0), root(0) {}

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
        std::vector<int> spine;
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
    Likelihood(const CltGenGenotypeMat &genos, const Tree &tree,
               const std::vector<int> *active = nullptr)
        : sites(active ? static_cast<int>(active->size()) : genos.GetNumSites()), q(tree.size(), sites), down(tree.size(), sites),
          outside(tree.size(), sites), trialQ(tree.size(), sites), trialDown(tree.size(), sites),
          base(0.0), gain(0.0), changed(tree.size())
    {
        for (int v : tree.order) {
            if (!tree.leaf(v)) continue;
            for (int s = 0; s < sites; ++s) {
                const int site = active ? (*active)[s] : s;
                double p = genos.GetGenotypeProbAllele0At(tree.label[v], site);
                p = std::max(1e-5, std::min(1.0 - 1e-5, p));
                base += std::log(p);
                q[v][s] = std::log((1.0 - p) / p);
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
        updateOutside(tree);
    }

    void updateOutside(const Tree &tree) {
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

    // Recheck each proposal after earlier moves from the same scan. Subtrees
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
    Table q, down, outside, trialQ, trialDown;
    double base, gain;

private:
    std::vector<unsigned char> changed;
    std::vector<int> changedNodes;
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
                path[child][s] = std::max(lk.q[root][s], std::max(side[root][s], lk.down[other][s]));
            }
            scanReroot(root, child, best);
        }
        return best;
    }

private:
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

enum SearchMode { Nni, Spr, Reroot, GlobalRoot };

std::vector<Move> findMoves(const Tree &tree, const Likelihood &lk, SearchMode mode, int threads)
{
    if (mode == GlobalRoot) {
        Neighborhood scan(tree, lk);
        Move move = scan.reroot(tree.root);
        return move.src < 0 ? std::vector<Move>() : std::vector<Move>{move};
    }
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
    int accepted = 0;
    for (const auto &move : proposals) {
        if (accepted == budget) break;
        if (mode == Nni && (tree.parent[move.src] < 0 || tree.parent[move.src] == tree.root ||
                            tree.sibling(tree.parent[move.src]) != move.dst)) continue;
        Tree candidate = tree;
        if (move.type == REROOT) {
            if (!tree.canReroot(move.src, move.dst)) continue;
            candidate.reroot(move.src, move.dst);
        } else {
            if (!tree.canRegraft(move.src, move.dst)) continue;
            candidate.regraft(move.src, move.dst);
        }
        double next = lk.trialGain(tree, candidate);
        if (next > lk.gain + minGain) {
            tree = std::move(candidate);
            lk.accept(next);
            ++accepted;
        }
    }
    if (accepted) lk.updateOutside(tree);
    return accepted;
}

std::vector<int> informativeSites(const CltGenGenotypeMat &genos)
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
    Tree tree = genos.GetNumHaps() == 1 ? Tree() : Tree(parseTree(genos, initial));
    // With odds of one sign the all-reference or all-mutant solution
    // is independent of tree topology. Keep those sites in the certificate.
    auto active = informativeSites(genos);
    njOnly |= active.empty();
    Likelihood lk(genos, tree, njOnly ? nullptr : &active);
    std::string initialNewick = tree.newick(tree.root, names) + ";";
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
    double likelihood;
    if (lk.sites == genos.GetNumSites()) {
        if (!callsPath.empty()) lk.writeCalls(tree, callsPath);
        likelihood = lk.base + lk.gain;
    } else {
        Likelihood certificate(genos, tree);
        if (!callsPath.empty()) certificate.writeCalls(tree, callsPath);
        likelihood = certificate.base + certificate.gain;
    }
    return {tree.newick(tree.root, names) + ";", likelihood, initialNewick};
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
