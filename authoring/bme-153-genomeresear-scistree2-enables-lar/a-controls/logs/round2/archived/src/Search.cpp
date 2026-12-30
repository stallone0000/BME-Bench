#include "Search.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <cctype>
#include <memory>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <queue>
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

Tree likelihood_join(const Matrix &input) {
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

namespace {

struct SiteTable {
    int width;
    std::vector<float> data;
    SiteTable(int nodes, int sites) : width(sites), data(nodes * sites) {}
    float *operator[](int node) { return data.data() + node * width; }
    const float *operator[](int node) const { return data.data() + node * width; }
};

struct ScratchTable {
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
        thread_local ScratchTable changed_q, changed_in, off_path, upward;
        changed_q.reserve(nodes, sites);
        changed_in.reserve(nodes, sites);
        off_path.reserve(nodes, sites);
        upward.reserve(nodes, sites);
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
    threads = std::min(threads, nodes);
    constexpr double minimum_gain = 0.002;

    const auto graft = [&](Move move) {
        const int junction = tree.parent[move.source];
        tree.prune(move.source);
        tree.graft(move.source, move.target, junction);
        scorer.refresh(tree);
        ++accepted;
    };

    const auto change_root = [&](Move move) {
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

    // Cheap NNI sweeps remove most local error before evaluating distant grafts.
    const auto nni_sweep = [&]() {
        const int start = accepted;
        for (int v = tree.leaves; v < nodes && accepted < iterations; ++v) {
            const Move move = scorer.nni(tree, v);
            if (move.gain > minimum_gain) graft(move);
        }
        return accepted > start;
    };

    if (reroot && accepted < iterations) {
        const Move move = scorer.reroot(tree, tree.root);
        if (move.gain > minimum_gain) change_root(move);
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
                if (best.gain > minimum_gain) graft(best);
            }
        }
        if (reroot && accepted < iterations) {
            const Move best = best_reroot();
            if (best.gain > minimum_gain) change_root(best);
        }
        if (accepted == start) break;
        nni_sweep();
    }
    while (accepted < iterations && nni_sweep()) {}
    return tree;
}
