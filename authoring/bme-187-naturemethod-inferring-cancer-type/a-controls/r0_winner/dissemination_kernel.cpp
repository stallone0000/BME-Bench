#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using Bits = uint64_t;
using Path = __uint128_t;
constexpr int max_clones = 30;
constexpr int max_sites = 7;
constexpr int missing = -1;

int count(Bits bits) { return __builtin_popcountll(bits); }
Bits bit(int index) { return Bits{1} << index; }

struct Score {
    int m, c, s;
    bool operator==(const Score &other) const {
        return std::tie(m, c, s) == std::tie(other.m, other.c, other.s);
    }
    bool dominates(const Score &other) const {
        return m <= other.m && c <= other.c && s <= other.s;
    }
};

struct State {
    Path path = 0;
    Bits routes = 0;
    uint32_t repeated = 0, seeded = 0;
    uint8_t m = 0, rec = 0, primary = 0, lower = 0, sources = 0, sites = 1;

    // Sources and reached sites follow from routes. The migration bound
    // follows from m and the labels of the remaining forest's parents.
    bool operator==(const State &other) const {
        return path == other.path && routes == other.routes &&
               repeated == other.repeated && seeded == other.seeded &&
               m == other.m && rec == other.rec && primary == other.primary;
    }
};

struct StateHash {
    size_t operator()(const State &state) const {
        auto mix = [](Bits x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        return mix(static_cast<Bits>(state.path)) ^
               mix(static_cast<Bits>(state.path >> 64) + 77 * state.routes) ^
               mix(state.repeated + (Bits{state.seeded} << 30) +
                   (Bits{state.m} << 51) + (Bits{state.rec} << 57)) ^
               mix(Bits{state.primary} + 10291);
    }
};

struct Edge {
    Bits routes = 0;
    uint8_t m = 0, primary = 0, sources = 0, sites = 0;
    double genetic = 0, organ = 0;
};

struct Node {
    std::array<int, max_sites> next;
    uint8_t parent_site;
    bool parent_seeded;
    Node(int site, bool seeded) : parent_site(site), parent_seeded(seeded) {
        next.fill(missing);
    }
};

struct Group {
    Score score;
    int primary;
};

using Assignment = std::array<uint8_t, max_clones>;

struct Patient {
    int n, k, dimension, start;
    bool chain;
    std::vector<int> order, depth, parent, witness, clone_depth;
    std::vector<double> genetic, organ;
    std::vector<std::vector<int>> children, pending;
    std::vector<std::array<std::array<Edge, max_sites>, max_sites>> edges;
    std::vector<std::array<Edge, max_sites>> observed;
    std::vector<std::array<int, max_sites>> child_cost;
    // Indexed by allowed source mask, incoming clone, and parent's site.
    std::vector<std::vector<std::array<int, max_sites>>> costs;
    std::vector<int> root_cost;
    std::vector<Score> front;
    std::vector<Group> groups;
    std::vector<std::vector<Node>> graph;
    State initial;

    Patient(int clones, int sites, const int *p, const int *w, const double *g, const double *o)
        : n(clones), k(sites), dimension(2*n*k + n + k*k), parent(p, p+n),
          witness(w, w+n), clone_depth(n), genetic(g, g+n), organ(o, o+k),
          children(n), pending(n), edges(n), observed(n), child_cost(n),
          costs(1 << k, std::vector<std::array<int, max_sites>>(n)),
          root_cost(1 << k), graph(n) {
        for (int i = 1; i < n; ++i) children[parent[i]].push_back(i);
        visit(0, 0);
        chain = depth.back() == n-1;
        // At each level, the remaining forest consists of the next clone and
        // siblings along its path that have yet to be visited.
        std::vector<int> forest{0};
        for (int level = 0; level < n; ++level) {
            int node = order[level];
            pending[level] = forest;
            forest.erase(forest.begin());
            forest.insert(forest.begin(), children[node].begin(), children[node].end());
        }
        for (int node = 0; node < n; ++node) {
            for (int site = 0; site < k; ++site) {
                for (int destination = 0; destination < k; ++destination) {
                    if ((witness[node] & bit(destination)) && site != destination)
                        add(observed[node][site], site, destination, -std::log(0.01));
                }
                for (int source = 0; source < k; ++source) {
                    auto &edge = edges[node][source][site];
                    edge = observed[node][site];
                    if (node && source != site) add(edge, source, site, genetic[node]);
                }
            }
        }
        for (int mask = 1; mask < (1 << k); mask += 2) {
            auto &dp = costs[mask];
            for (int node = n-1; node > 0; --node) {
                for (int source = 0; source < k; ++source) {
                    int best = 1000;
                    for (int site = 0; site < k; ++site) {
                        const auto &edge = edges[node][source][site];
                        if (edge.sources & ~mask) continue;
                        int value = edge.m;
                        for (int child : children[node]) value += dp[child][site];
                        best = std::min(best, value);
                    }
                    dp[node][source] = best;
                }
            }
            int value = observed[0][0].m;
            for (int child : children[0]) value += dp[child][0];
            root_cost[mask] = value;
        }
        const auto &dp = costs.back();
        for (int node = 1; node < n; ++node) {
            for (int site = 0; site < k; ++site) {
                int sum = 0;
                for (int child : children[node]) sum += dp[child][site];
                child_cost[node][site] = sum;
            }
        }
        const auto &root = observed[0][0];
        initial.routes = root.routes;
        initial.m = root.m;
        initial.primary = root.primary;
        initial.sites = root.sites | 1;
        initial.sources = root.sources;
        initial.seeded = root.m != 0;
        initial.lower = root_cost.back();
        find_front();
        build_graph();
    }

    void visit(int node, int d) {
        order.push_back(node);
        depth.push_back(d);
        clone_depth[node] = d;
        for (int child : children[node]) visit(child, d+1);
    }

    void add(Edge &edge, int source, int destination, double cost) const {
        edge.routes |= bit(source*k+destination);
        edge.sources |= bit(source);
        edge.sites |= bit(destination) | bit(source);
        ++edge.m;
        edge.genetic += cost;
        if (source == 0) {
            ++edge.primary;
            edge.organ += organ[destination];
        }
    }

    int parent_site(const State &state, int level) const {
        return path_site(state.path, chain ? 0 : depth[level]-1);
    }

    static int path_site(Path path, int d) { return (path >> (3*d)) & 7; }

    State advance(State state, int level, int site, bool reporting) const {
        int d = depth[level], node = order[level];
        int source = parent_site(state, level);
        const auto &edge = edges[node][source][site];
        if (chain) {
            // On a clone chain, active edges all expire at the end. Only the
            // latest uncounted occurrence of each route can recur again.
            Bits active = state.path >> 3;
            state.rec += count(active & edge.routes);
            active &= ~edge.routes;
            if (source != site) active |= bit(source*k+site);
            state.path = (Path(active) << 3) | site;
            state.seeded = reporting && observed[node][site].m;
        } else {
            if (state.routes & edge.routes) {
                uint32_t earlier = 0;
                for (int j = 1; j < d; ++j) {
                    if (state.repeated & bit(j)) continue;
                    int a = path_site(state.path, j-1), b = path_site(state.path, j);
                    if (a != b && (edge.routes & bit(a*k+b))) earlier |= bit(j);
                }
                state.rec += count(earlier);
                state.repeated |= earlier;
            }
            if (reporting) {
                if (source != site) state.seeded |= bit(d-1);
                if (observed[node][site].m) state.seeded |= bit(d);
            }
            state.path |= Path(site) << (3*d);
            int keep = level+1 < n ? depth[level+1] : 0;
            state.path &= (Path(1) << (3*keep)) - 1;
            state.repeated &= bit(keep)-1;
            state.seeded &= bit(keep)-1;
        }
        state.m += edge.m;
        state.routes |= edge.routes;
        state.sites |= edge.sites;
        state.sources |= edge.sources;
        state.lower += edge.m + child_cost[node][site] - costs.back()[node][source];
        if (reporting) state.primary += edge.primary;
        return state;
    }

    Score score(const State &state) const {
        return {state.m, count(state.routes) + state.rec, count(state.sources)};
    }

    void insert(Score candidate) {
        for (const Score &other : front) if (other.dominates(candidate)) return;
        front.erase(std::remove_if(front.begin(), front.end(), [&](Score other) {
            return candidate.dominates(other);
        }), front.end());
        front.push_back(candidate);
    }

    // Conditional migration bounds for a restricted set of seeding sites.
    int min_remaining(const State &state, int level, int mask) const {
        if (chain) return state.m + costs[mask][order[level]][parent_site(state, level)];
        int lower = state.m;
        for (int node : pending[level]) {
            int source = path_site(state.path, clone_depth[parent[node]]);
            lower += costs[mask][node][source];
        }
        return lower;
    }

    bool can_reach(const State &state, int level, bool reporting) const {
        // Every site still absent must introduce at least one new route
        // before the root can reach its witnesses.
        int c = count(state.routes) + state.rec + k - count(state.sites);
        int sources = state.sources | 1;
        int s = count(sources);
        if (reporting) {
            for (const auto &target : front) {
                if (target.m < state.lower || target.c < c || target.s < s) continue;
                if (target.s == k || target.s > s+1) return true;
                for (int mask = sources; mask < (1 << k); mask = (mask+1) | sources) {
                    if (count(mask) != target.s || root_cost[mask] > target.m) continue;
                    if (min_remaining(state, level, mask) <= target.m) return true;
                }
            }
            return false;
        }
        Score unrestricted{state.lower, c, s};
        if (std::any_of(front.begin(), front.end(), [&](Score other) {
                return other.dominates(unrestricted);
            })) return false;
        for (int mask = sources; mask < (1 << k); mask = (mask+1) | sources) {
            int m = std::max<int>(state.lower, root_cost[mask]);
            Score lower{m, c, count(mask)};
            if (std::any_of(front.begin(), front.end(), [&](Score other) {
                    return other.dominates(lower);
                })) continue;
            lower.m = std::max(lower.m, min_remaining(state, level, mask));
            if (std::none_of(front.begin(), front.end(), [&](Score other) {
                    return other.dominates(lower);
                })) return true;
        }
        return false;
    }

    void find_front() {
        // One minimum-migration history for every allowed source set gives
        // initial upper bounds. The search then certifies the entire front.
        for (int mask = 1; mask < (1 << k); mask += 2) {
            if (root_cost[mask] > root_cost[1]) continue;
            State state = initial;
            for (int level = 1; level < n; ++level) {
                int node = order[level];
                int source = parent_site(state, level);
                int best_site = 0, best = 1000;
                for (int site = 0; site < k; ++site) {
                    const auto &edge = edges[node][source][site];
                    if (edge.sources & ~mask) continue;
                    int value = edge.m;
                    for (int child : children[node]) value += costs[mask][child][site];
                    if (value < best) {
                        best = value;
                        best_site = site;
                    }
                }
                state = advance(state, level, best_site, false);
            }
            insert(score(state));
        }
        std::vector<std::unordered_set<State, StateHash>> seen(n);
        std::function<void(int, State)> search = [&](int level, State state) {
            if (level == n) {
                insert(score(state));
                return;
            }
            if (!can_reach(state, level, false) || !seen[level].insert(state).second) return;
            int node = order[level], source = parent_site(state, level);
            std::array<std::pair<int, int>, max_sites> candidates;
            for (int site = 0; site < k; ++site) {
                candidates[site] = {edges[node][source][site].m + child_cost[node][site], site};
            }
            std::sort(candidates.begin(), candidates.begin()+k);
            for (int i = 0; i < k; ++i) search(level+1, advance(state, level, candidates[i].second, false));
        };
        search(1, initial);
        std::sort(front.begin(), front.end(), [](Score a, Score b) {
            return std::tie(a.m, a.c, a.s) < std::tie(b.m, b.c, b.s);
        });
    }

    void build_graph() {
        std::vector<std::unordered_map<State, int, StateHash>> memo(n);
        std::map<std::array<int, 4>, int> terminals;
        std::function<int(int, State)> build = [&](int level, State state) {
            if (level == n) {
                Score x = score(state);
                if (std::find(front.begin(), front.end(), x) == front.end()) return missing;
                auto [it, inserted] = terminals.emplace(std::array<int, 4>{x.m, x.c, x.s, state.primary}, groups.size());
                if (inserted) groups.push_back({x, state.primary});
                return it->second;
            }
            auto existing = memo[level].find(state);
            if (existing != memo[level].end()) return existing->second;
            if (!can_reach(state, level, true)) return missing;
            int parent_depth = chain ? 0 : depth[level]-1;
            Node node(parent_site(state, level), state.seeded & bit(parent_depth));
            bool valid = false;
            for (int site = 0; site < k; ++site) {
                node.next[site] = build(level+1, advance(state, level, site, true));
                valid |= node.next[site] != missing;
            }
            int id = missing;
            if (valid) {
                id = graph[level].size();
                graph[level].push_back(node);
            }
            memo[level].emplace(state, id);
            return id;
        };
        start = build(1, initial);
    }

    using Weights = std::vector<std::array<std::array<double, max_sites>, max_sites>>;
    using Layers = std::vector<std::vector<double>>;

    double root_weight(double genetic_coefficient, double organ_coefficient) const {
        const auto &root = observed[0][0];
        return std::exp(-genetic_coefficient*root.genetic - organ_coefficient*root.organ);
    }

    Weights transition_weights(double genetic_coefficient, double organ_coefficient) const {
        Weights weights(n);
        for (int level = 1; level < n; ++level) {
            int clone = order[level];
            for (int source = 0; source < k; ++source) {
                for (int site = 0; site < k; ++site) {
                    const auto &edge = edges[clone][source][site];
                    weights[level][source][site] = std::exp(-genetic_coefficient*edge.genetic - organ_coefficient*edge.organ);
                }
            }
        }
        return weights;
    }

    std::vector<double> partition(double genetic_coefficient, double organ_coefficient) const {
        auto weights = transition_weights(genetic_coefficient, organ_coefficient);
        std::vector<double> forward(graph[1].size());
        forward[start] = root_weight(genetic_coefficient, organ_coefficient);
        for (int level = 1; level < n; ++level) {
            std::vector<double> following(level+1 < n ? graph[level+1].size() : groups.size());
            for (size_t id = 0; id < forward.size(); ++id) {
                const auto &node = graph[level][id];
                double mass = forward[id];
                if (!mass) continue;
                for (int site = 0; site < k; ++site) {
                    int next = node.next[site];
                    if (next != missing) following[next] += mass * weights[level][node.parent_site][site];
                }
            }
            forward = std::move(following);
        }
        return forward;
    }

    void calibration(double *out) const {
        auto uniform = partition(0, 0);
        // Fixing a mean's denominator makes its contribution additive
        // across transitions. Read only matching groups from each pass.
        std::map<int, std::vector<double>> genetics, organs;
        for (const auto &group : groups) {
            int m = group.score.m, t = group.primary;
            if (!genetics.count(m)) genetics.emplace(m, partition(7.0/m, 0));
            if (!organs.count(t)) organs.emplace(t, partition(0, 4.0/t));
        }
        for (size_t i = 0; i < groups.size(); ++i) {
            auto group = groups[i];
            auto score = group.score;
            out[6*i+0] = score.m;
            out[6*i+1] = score.c;
            out[6*i+2] = score.s;
            out[6*i+3] = uniform[i];
            out[6*i+4] = genetics.at(score.m)[i];
            out[6*i+5] = organs.at(group.primary)[i];
        }
    }

    int origin(int clone, int site) const { return clone*k + site; }
    int seed(int clone) const { return n*k + clone; }
    int route(int source, int site) const { return n*k+n + source*k+site; }
    int destination(int clone, int site) const { return n*k+n+k*k + clone*k+site; }

    void migration(std::vector<double> &features, int clone, int source, int site, double mass) const {
        features[route(source, site)] += mass;
        features[destination(clone, site)] += mass;
    }

    void add_witnesses(std::vector<double> &features, int clone, int site, double mass) const {
        if (observed[clone][site].m) features[seed(clone)] += mass;
        for (int target = 0; target < k; ++target) {
            if (site != target && (witness[clone] & bit(target))) migration(features, clone, site, target, mass);
        }
    }

    Layers backward(const Weights &weights, std::vector<double> terminal) const {
        Layers suffix(n+1);
        suffix[n] = std::move(terminal);
        for (int level = n-1; level > 0; --level) {
            suffix[level].resize(graph[level].size());
            for (size_t id = 0; id < graph[level].size(); ++id) {
                const auto &node = graph[level][id];
                double value = 0;
                for (int site = 0; site < k; ++site) {
                    int next = node.next[site];
                    if (next != missing) value += weights[level][node.parent_site][site] * suffix[level+1][next];
                }
                suffix[level][id] = value;
            }
        }
        return suffix;
    }

    Assignment sample(const Weights &weights, const Layers &suffix, std::mt19937_64 &random) const {
        Assignment labels{};
        int id = start;
        for (int level = 1; level < n; ++level) {
            const auto &node = graph[level][id];
            double draw = std::generate_canonical<double, 53>(random) * suffix[level][id];
            int chosen = 0;
            for (int site = 0; site < k; ++site) {
                int next = node.next[site];
                if (next == missing || !suffix[level+1][next]) continue;
                chosen = site;
                draw -= weights[level][node.parent_site][site] * suffix[level+1][next];
                if (draw < 0) break;
            }
            labels[order[level]] = chosen;
            id = node.next[chosen];
        }
        return labels;
    }

    void marginals(const Weights &weights, const Layers &suffix, double mass,
                   std::vector<double> &features) const {
        std::vector<double> forward(graph[1].size());
        forward[start] = mass;
        for (int level = 1; level < n; ++level) {
            int clone = order[level], p = parent[clone];
            std::vector<double> next_forward(suffix[level+1].size());
            std::array<double, max_sites> origins{};
            std::array<std::array<double, max_sites>, max_sites> migrations{};
            double new_seeds = 0;
            for (size_t id = 0; id < forward.size(); ++id) {
                double prefix = forward[id];
                if (!prefix) continue;
                const auto &node = graph[level][id];
                int source = node.parent_site;
                for (int site = 0; site < k; ++site) {
                    int next = node.next[site];
                    if (next == missing || !suffix[level+1][next]) continue;
                    double next_prefix = prefix * weights[level][source][site];
                    next_forward[next] += next_prefix;
                    double usage = next_prefix * suffix[level+1][next];
                    origins[site] += usage;
                    if (source != site) {
                        migrations[source][site] += usage;
                        if (!node.parent_seeded) new_seeds += usage;
                    }
                }
            }
            features[seed(p)] += new_seeds;
            for (int site = 0; site < k; ++site) {
                features[origin(clone, site)] += origins[site];
                add_witnesses(features, clone, site, origins[site]);
                for (int source = 0; source < k; ++source)
                    if (source != site) migration(features, p, source, site, migrations[source][site]);
            }
            forward = std::move(next_forward);
        }
        double total = mass*suffix[1][start];
        features[origin(0, 0)] += total;
        add_witnesses(features, 0, 0, total);
    }

    std::vector<Assignment> reference(const double *theta, int limit, std::vector<double> &features, bool &enumerate) const {
        enumerate = backward(transition_weights(0, 0), std::vector<double>(groups.size(), 1))[1][start] <= limit;
        // Each terminal group fixes both denominators, so the remaining
        // terminal weight only depends on the parsimony coordinates.
        std::map<std::pair<int, int>, std::vector<double>> terminal_weights;
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto &group = groups[i];
            const auto &score = group.score;
            auto &terminal = terminal_weights[{score.m, group.primary}];
            terminal.resize(groups.size());
            terminal[i] = std::exp(-3*(theta[0]*score.m + theta[1]*score.c + theta[2]*score.s));
        }
        std::vector<Assignment> candidates;
        std::mt19937_64 random(582913);
        double total = 0;
        for (const auto &[denominators, terminal] : terminal_weights) {
            auto [m, t] = denominators;
            auto weights = transition_weights(2.0/m, 1.0/t);
            auto suffix = backward(weights, terminal);
            double root = root_weight(2.0/m, 1.0/t);
            total += root*suffix[1][start];
            marginals(weights, suffix, root, features);
            if (!enumerate) {
                // A weighted reservoir across the denominator groups avoids
                // keeping their backward tables simultaneously.
                if (candidates.empty()) candidates.resize(limit);
                double take = root*suffix[1][start] / total;
                for (auto &candidate : candidates)
                    if (std::generate_canonical<double, 53>(random) < take)
                        candidate = sample(weights, suffix, random);
            }
        }
        for (double &value : features) value /= total;
        if (enumerate) {
            Assignment labels{};
            std::function<void(int,int)> list = [&](int level, int id) {
                if (level == n) {
                    candidates.push_back(labels);
                    return;
                }
                for (int site = 0; site < k; ++site) {
                    int next = graph[level][id].next[site];
                    if (next == missing) continue;
                    labels[order[level]] = site;
                    list(level+1, next);
                }
            };
            list(1, start);
        } else {
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        }
        return candidates;
    }

    bool eligible(const Assignment &labels) const {
        int id = start;
        for (int level = 1; level < n; ++level) {
            id = graph[level][id].next[labels[order[level]]];
            if (id == missing) return false;
        }
        return true;
    }

    // Linear optimization over complete feature vectors is another backward
    // pass on the same graph, with minimum in place of the partition sum.
    Assignment linear_best(const std::vector<double> &direction) const {
        std::vector<double> next(groups.size());
        std::vector<std::vector<uint8_t>> choices(n);
        for (int level = n-1; level > 0; --level) {
            int clone = order[level], p = parent[clone];
            std::array<double, max_sites> own{};
            std::array<std::array<double, max_sites>, max_sites> incoming{};
            for (int site = 0; site < k; ++site) {
                own[site] = direction[origin(clone, site)];
                if (observed[clone][site].m) own[site] += direction[seed(clone)];
                for (int dest = 0; dest < k; ++dest) {
                    if (site != dest && (witness[clone] & bit(dest)))
                        own[site] += direction[route(site, dest)] + direction[destination(clone, dest)];
                }
                for (int source = 0; source < k; ++source) {
                    if (source != site)
                        incoming[source][site] = direction[route(source, site)] + direction[destination(p, site)];
                }
            }
            std::vector<double> value(graph[level].size());
            choices[level].resize(value.size());
            for (size_t id = 0; id < value.size(); ++id) {
                const auto &node = graph[level][id];
                double best = std::numeric_limits<double>::infinity();
                int source = node.parent_site;
                for (int site = 0; site < k; ++site) {
                    int to = node.next[site];
                    if (to == missing) continue;
                    double cost = next[to] + own[site] + incoming[source][site];
                    if (source != site && !node.parent_seeded) cost += direction[seed(p)];
                    if (cost < best) {
                        best = cost;
                        choices[level][id] = site;
                    }
                }
                value[id] = best;
            }
            next = std::move(value);
        }
        Assignment labels{};
        int id = start;
        for (int level = 1; level < n; ++level) {
            int site = choices[level][id];
            labels[order[level]] = site;
            id = graph[level][id].next[site];
        }
        return labels;
    }

    struct Atom {
        Assignment labels;
        std::vector<std::pair<int, double>> entries;
        double norm = 0, target = 0;
    };

    struct Panel {
        std::vector<int> ids;
        std::array<double, 6> weight{};
        double error = std::numeric_limits<double>::infinity();
    };

    Atom make_atom(const Assignment &labels, const std::vector<double> &target,
                   const std::vector<double> &scale) const {
        std::vector<double> features(dimension);
        for (int clone = 0; clone < n; ++clone) {
            int site = labels[clone];
            features[origin(clone, site)] = 1;
            add_witnesses(features, clone, site, 1);
            if (clone && labels[parent[clone]] != site) {
                int p = parent[clone];
                migration(features, p, labels[p], site, 1);
                features[seed(p)] = 1;
            }
        }
        Atom atom{labels, {}};
        for (int i = 0; i < dimension; ++i) {
            double value = features[i]*scale[i];
            if (!value) continue;
            atom.entries.emplace_back(i, value);
            atom.norm += value*value;
            atom.target += value*target[i];
        }
        return atom;
    }

    static double dot(const Atom &atom, const std::vector<double> &dense) {
        double value = 0;
        for (auto [index, feature] : atom.entries) value += feature*dense[index];
        return value;
    }

    static double dot(const Atom &left, const Atom &right) {
        double value = 0;
        size_t i = 0, j = 0;
        while (i < left.entries.size() && j < right.entries.size()) {
            auto [a, x] = left.entries[i];
            auto [b, y] = right.entries[j];
            if (a == b) value += x*y;
            i += a <= b;
            j += b <= a;
        }
        return value;
    }

    static Panel fit(std::vector<int> ids, const std::vector<Atom> &atoms) {
        Panel panel;
        panel.ids = std::move(ids);
        int size = panel.ids.size();
        double gram[6][6]{}, target[6]{};
        for (int i = 0; i < size; ++i) {
            const auto &atom = atoms[panel.ids[i]];
            gram[i][i] = atom.norm;
            target[i] = atom.target;
            for (int j = 0; j < i; ++j) gram[j][i] = gram[i][j] = dot(atom, atoms[panel.ids[j]]);
        }
        for (int i = 0; i < size; ++i) panel.weight[i] = 1.0/size;
        int active = (1 << size)-1;
        for (int iteration = 0; iteration < 40; ++iteration) {
            int index[6], length = 0;
            for (int i = 0; i < size; ++i) if (active & bit(i)) index[length++] = i;
            double matrix[7][8]{};
            for (int i = 0; i < length; ++i) {
                for (int j = 0; j < length; ++j) matrix[i][j] = gram[index[i]][index[j]];
                matrix[i][i] += 1e-9;
                matrix[i][length] = matrix[length][i] = 1;
                matrix[i][length+1] = target[index[i]];
            }
            matrix[length][length+1] = 1;
            for (int i = 0; i <= length; ++i) {
                int pivot = i;
                for (int j = i+1; j <= length; ++j)
                    if (std::abs(matrix[j][i]) > std::abs(matrix[pivot][i])) pivot = j;
                for (int j = i; j <= length+1; ++j) std::swap(matrix[pivot][j], matrix[i][j]);
                double divisor = matrix[i][i];
                for (int j = i; j <= length+1; ++j) matrix[i][j] /= divisor;
                for (int j = 0; j <= length; ++j) {
                    if (j == i) continue;
                    double factor = matrix[j][i];
                    for (int l = i; l <= length+1; ++l) matrix[j][l] -= factor*matrix[i][l];
                }
            }
            double fraction = 1;
            int drop = missing;
            for (int i = 0; i < length; ++i) {
                double proposal = matrix[i][length+1];
                if (proposal >= 0) continue;
                double step = panel.weight[index[i]] / (panel.weight[index[i]]-proposal);
                if (step < fraction) {
                    fraction = step;
                    drop = index[i];
                }
            }
            for (int i = 0; i < length; ++i)
                panel.weight[index[i]] = std::max(0.0, (1-fraction)*panel.weight[index[i]] + fraction*matrix[i][length+1]);
            if (drop != missing) {
                panel.weight[drop] = 0;
                active &= ~bit(drop);
                continue;
            }
            int add = missing;
            double smallest = -1e-8;
            for (int i = 0; i < size; ++i) {
                if (active & bit(i)) continue;
                double gradient = matrix[length][length+1] - target[i];
                for (int j = 0; j < size; ++j) gradient += gram[i][j]*panel.weight[j];
                if (gradient < smallest) {
                    smallest = gradient;
                    add = i;
                }
            }
            if (add == missing) break;
            active |= bit(add);
        }
        panel.error = 0;
        for (int i = 0; i < size; ++i) {
            panel.error -= 2*target[i]*panel.weight[i];
            for (int j = 0; j < size; ++j) panel.error += gram[i][j]*panel.weight[i]*panel.weight[j];
        }
        return panel;
    }

    std::vector<double> mixture(const Panel &panel, const std::vector<Atom> &atoms, int skip = -1) const {
        std::vector<double> mixture(dimension);
        for (size_t i = 0; i < panel.ids.size(); ++i) {
            if (static_cast<int>(i) == skip) continue;
            for (auto [index, value] : atoms[panel.ids[i]].entries)
                mixture[index] += panel.weight[i]*value;
        }
        return mixture;
    }

    std::vector<std::pair<Assignment, double>> compress(const double *theta) const {
        std::vector<double> target(dimension), scale(dimension);
        constexpr int pool_size = 1400;
        bool complete;
        auto candidates = reference(theta, pool_size, target, complete);
        for (int i = 0; i < dimension; ++i) {
            if (i < n*k) scale[i] = 1/(0.066*std::sqrt(n));
            else if (i < n*k+n) scale[i] = 1/(0.043*std::sqrt(n));
            else if (i < n*k+n+k*k) scale[i] = 1/(0.057*std::sqrt(k));
            else scale[i] = 1/(0.0435*std::sqrt(n));
            target[i] *= scale[i];
        }
        std::vector<Atom> atoms;
        std::map<Assignment, int> indices;
        auto insert = [&](const Assignment &labels) {
            auto [it, fresh] = indices.emplace(labels, atoms.size());
            if (fresh) atoms.push_back(make_atom(labels, target, scale));
            return it->second;
        };
        for (const auto &labels : candidates) insert(labels);
        using Rank = std::pair<double, int>;
        auto add_oracle = [&](std::vector<double> direction) {
            for (int i = 0; i < dimension; ++i) direction[i] *= scale[i];
            return insert(linear_best(direction));
        };
        auto shortlist = [&](const std::vector<double> &base, double step, const std::vector<int> &used,
                             bool line_search, int keep) {
            std::vector<double> residual(dimension);
            for (int i = 0; i < dimension; ++i) residual[i] = base[i]-target[i];
            double norm = std::inner_product(base.begin(), base.end(), base.begin(), 0.0);
            double gradient = std::inner_product(base.begin(), base.end(), residual.begin(), 0.0);
            std::vector<Rank> ranks;
            ranks.reserve(atoms.size());
            for (size_t j = 0; j < atoms.size(); ++j) {
                if (std::find(used.begin(), used.end(), j) != used.end()) continue;
                const auto &atom = atoms[j];
                double a = dot(atom, residual);
                double value = 2*a*step + atom.norm*step*step;
                if (line_search) {
                    double curvature = std::max(1e-14, atom.norm + norm - 2*dot(atom, base));
                    double derivative = a-gradient;
                    double t = std::clamp(-derivative/curvature, 0.0, 1.0);
                    value = t*(2*derivative+t*curvature);
                }
                ranks.emplace_back(value, j);
            }
            keep = std::min<int>(keep, ranks.size());
            std::partial_sort(ranks.begin(), ranks.begin()+keep, ranks.end());
            ranks.resize(keep);
            return ranks;
        };

        auto extend = [&](Panel panel) {
            while (panel.ids.size() < 6 && panel.ids.size() < atoms.size()) {
                auto base = mixture(panel, atoms);
                if (!complete) {
                    auto direction = base;
                    for (int i = 0; i < dimension; ++i) direction[i] -= target[i];
                    add_oracle(std::move(direction));
                }
                Panel best;
                for (auto [value, id] : shortlist(base, 0, panel.ids, true, 9)) {
                    auto ids = panel.ids;
                    ids.push_back(id);
                    auto trial = fit(std::move(ids), atoms);
                    if (trial.error < best.error) best = std::move(trial);
                }
                panel = std::move(best);
            }
            return panel;
        };

        size_t graph_size = 0;
        for (const auto &layer : graph) graph_size += layer.size();
        auto refine = [&](Panel panel, int rounds, bool oracle) {
            for (int round = 0; round < rounds; ++round) {
                double previous = panel.error;
                for (size_t slot = 0; slot < panel.ids.size(); ++slot) {
                    double weight = panel.weight[slot];
                    auto base = mixture(panel, atoms, slot);
                    auto ids = panel.ids;
                    auto labels = atoms[ids[slot]].labels;
                    Panel best = panel;
                    auto test = [&](int id) {
                        if (std::find(panel.ids.begin(), panel.ids.end(), id) != panel.ids.end()) return;
                        ids[slot] = id;
                        auto trial = fit(ids, atoms);
                        if (trial.error < best.error - 1e-10) best = std::move(trial);
                    };
                    for (auto [value, id] : shortlist(base, std::max(0.035, weight), panel.ids, false, 8)) test(id);
                    if (weight < 1-1e-10) {
                        auto normalized = base;
                        for (double &value : normalized) value /= 1-weight;
                        for (auto [value, id] : shortlist(normalized, 0, panel.ids, true, 4)) test(id);
                    }
                    if (oracle) {
                        auto current = mixture(panel, atoms);
                        for (int i = 0; i < dimension; ++i) current[i] -= target[i];
                        for (double penalty : {0.0, 0.3, 0.85}) {
                            auto direction = current;
                            // Small label-change penalties produce several
                            // different eligible moves around the current row.
                            for (int clone = 1; clone < n; ++clone)
                                direction[origin(clone, labels[clone])] -= penalty*std::max(weight, 0.08)*scale[origin(clone, 0)];
                            test(add_oracle(std::move(direction)));
                        }
                        for (int clone = 1; clone < n; ++clone) {
                            auto local = labels;
                            for (int site = 0; site < k; ++site) {
                                if (site == labels[clone]) continue;
                                local[clone] = site;
                                if (eligible(local)) test(insert(local));
                            }
                        }
                    }
                    panel = std::move(best);
                }
                if (previous - panel.error < 1e-9) break;
            }
            return panel;
        };

        std::vector<double> zero(dimension);
        auto singleton = shortlist(zero, 1, {}, false, 8);
        auto best = refine(extend(fit({singleton.front().second}, atoms)), 6, !complete && graph_size < 10000);
        int restarts = complete ? (atoms.size() <= 6 ? 0 : 5) : (graph_size < 5000 ? 4 : 1);
        std::mt19937 random(838693);
        for (int i = 0; i < restarts; ++i) {
            int id = i < 2 && i+1 < static_cast<int>(singleton.size()) ? singleton[i+1].second : random() % atoms.size();
            auto trial = refine(extend(fit({id}, atoms)), 4, !complete && graph_size < 3000 && i < 2);
            if (trial.error < best.error) best = std::move(trial);
        }
        if (!complete && graph_size < 10000) best = refine(std::move(best), 7, true);
        std::vector<std::pair<Assignment, double>> result;
        for (size_t i = 0; i < best.ids.size(); ++i)
            if (best.weight[i] > 1e-10) result.emplace_back(atoms[best.ids[i]].labels, best.weight[i]);
        return result;
    }
};

}  // namespace

extern "C" {
void *patient_create(int n, int k, const int *parents, const int *witness,
                     const double *genetic, const double *organs) {
    return new Patient(n, k, parents, witness, genetic, organs);
}
void patient_free(void *handle) { delete static_cast<Patient *>(handle); }
int patient_groups(void *handle) { return static_cast<Patient *>(handle)->groups.size(); }
void patient_calibrate(void *handle, double *out) { static_cast<Patient *>(handle)->calibration(out); }
int patient_panel(void *handle, const double *theta, int *labels, double *weights) {
    auto &patient = *static_cast<Patient *>(handle);
    auto result = patient.compress(theta);
    for (size_t row = 0; row < result.size(); ++row) {
        const auto &[assignment, weight] = result[row];
        for (int clone = 0; clone < patient.n; ++clone) labels[row*patient.n+clone] = assignment[clone];
        weights[row] = weight;
    }
    return result.size();
}
}
