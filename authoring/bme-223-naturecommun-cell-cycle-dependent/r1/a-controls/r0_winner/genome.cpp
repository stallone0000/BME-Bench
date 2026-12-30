#include "path.hpp"

namespace {

using Row = vector<double>;

struct PairTerm {
    int first, second;
    Row values;

    double get(int a, int b, int secondSize) const {
        return values[a * secondSize + b];
    }
};

struct Model {
    vector<Row> unary;
    vector<PairTerm> pairs;
    vector<vector<int>> incident;

    explicit Model(int size) : unary(size), incident(size) {}

    PairTerm& add(int first, int second) {
        int index = pairs.size();
        incident[first].push_back(index);
        incident[second].push_back(index);
        pairs.push_back({first, second, Row(unary[first].size() * unary[second].size())});
        return pairs.back();
    }

    int other(int edge, int v) const {
        const auto& term = pairs[edge];
        return term.first == v ? term.second : term.first;
    }

    double interaction(int edge, int v, int state, int neighborState) const {
        const auto& term = pairs[edge];
        int width = unary[term.second].size();
        return term.first == v ? term.get(state, neighborState, width)
                               : term.get(neighborState, state, width);
    }
};

struct Dosage {
    double total = 0;
    double contrast = 0;
};

Model buildModel(const Genome& g, vector<vector<int>>& opposite) {
    const int pathCount = g.paths.size();
    const int windowCount = g.windows.size();
    Model model(pathCount + g.chromosomes.size());
    vector<vector<int>> sites(pathCount);
    vector<vector<pair<int, double>>> overlaps(g.intervals.size());

    for (int i = 0; i < int(g.sites.size()); ++i) {
        sites[g.bp[2 * g.sites[i].interval].path_ID].push_back(i);
    }
    for (int i = 0; i < int(g.intervals.size()); ++i) {
        const auto& interval = g.intervals[i];
        for (int w = 0; w < windowCount; ++w) {
            const auto& window = g.windows[w];
            if (interval.chr != window.chr) continue;
            int length = min(interval.hi, window.hi) - max(interval.lo, window.lo) + 1;
            if (length > 0) {
                overlaps[i].emplace_back(w, double(length) / (window.hi - window.lo + 1));
            }
        }
    }

    vector<vector<vector<Dosage>>> profiles(pathCount);
    for (int v = 0; v < pathCount; ++v) {
        const auto& p = g.paths[v];
        if (p.n_centromere) {
            double weightSum = 0;
            for (int id : sites[v]) weightSum += g.sites[id].weight;
            for (int id : sites[v]) {
                double prior = log(g.sites[id].weight / (2 * weightSum));
                int a = model.unary[v].size();
                model.unary[v].insert(model.unary[v].end(), {prior, prior});
                opposite[v].insert(opposite[v].end(), {a + 1, a});
            }
        } else if (p.is_circle) {
            model.unary[v] = {log(0.25), log(0.5), log(0.25)};
            opposite[v] = {2, 1, 0};
        } else {
            model.unary[v] = {log(0.5), log(0.5)};
            opposite[v] = {1, 0};
        }

        int states = model.unary[v].size();
        profiles[v].assign(windowCount, vector<Dosage>(states));
        for (int a = 0; a < states; ++a) {
            if (a >= opposite[v][a]) continue;
            const Site* cut = p.n_centromere ? &g.sites[sites[v][a / 2]] : nullptr;
            bool distal = cut == nullptr;
            // The walk engine starts a bridge at its free telomere.
            for (int k = 0; k < int(p.nodes.size()); k += 2) {
                int node = p.nodes[k];
                int i = node / 2;
                bool atCut = cut && i == cut->interval;
                if (!distal && !atCut) continue;
                const auto& interval = g.intervals[i];
                for (auto [w, amount] : overlaps[i]) {
                    if (atCut) {
                        const auto& window = g.windows[w];
                        int lo = node % 2 ? interval.lo : cut->after + 1;
                        int hi = node % 2 ? cut->after : interval.hi;
                        int length = min(hi, window.hi) - max(lo, window.lo) + 1;
                        amount = double(max(0, length)) / (window.hi - window.lo + 1);
                    }
                    auto& dose = profiles[v][w][a];
                    dose.total -= amount;
                    dose.contrast += interval.hap ? amount : -amount;
                }
                distal = true;
            }
            for (auto& window : profiles[v]) {
                window[opposite[v][a]] = {-window[a].total, -window[a].contrast};
            }
        }
    }

    int phase[23] = {};
    for (int c = 0; c < int(g.chromosomes.size()); ++c) {
        const auto& chrom = g.chromosomes[c];
        int v = pathCount + c;
        phase[chrom.id] = v;
        model.unary[v] = {log1p(-chrom.flip), log(chrom.flip)};
        opposite[v] = {1, 0};
    }

    int size = model.unary.size();
    vector<vector<int>> edgeIndex(size, vector<int>(size, -1));
    auto pairValues = [&](int first, int second) -> Row& {
        int& index = edgeIndex[first][second];
        if (index < 0) {
            index = model.pairs.size();
            model.add(first, second);
        }
        return model.pairs[index].values;
    };
    for (int w = 0; w < windowCount; ++w) {
        const auto& window = g.windows[w];
        int phaseId = phase[window.chr];
        double observedTotal = window.total / window.st;
        double observedContrast = window.contrast / window.sc;
        vector<int> active;
        for (int v = 0; v < pathCount; ++v) {
            auto& profile = profiles[v][w];
            bool covered = false;
            for (auto& dose : profile) {
                covered |= dose.total != 0;
                dose.total /= window.st;
                dose.contrast /= window.sc;
            }
            if (!covered) continue;
            for (int a = 0; a < int(profile.size()); ++a) {
                const auto& dose = profile[a];
                model.unary[v][a] += observedTotal * dose.total
                    - (dose.total * dose.total + dose.contrast * dose.contrast) / 2;
            }
            if (observedContrast != 0) {
                auto& interaction = pairValues(v, phaseId);
                for (int a = 0; a < int(profile.size()); ++a) {
                    double value = observedContrast * profile[a].contrast;
                    interaction[2 * a] += value;
                    interaction[2 * a + 1] -= value;
                }
            }
            for (int u : active) {
                auto& interaction = pairValues(u, v);
                int index = 0;
                for (const auto& left : profiles[u][w]) {
                    for (const auto& right : profile) {
                        interaction[index++] -= left.total * right.total
                            + left.contrast * right.contrast;
                    }
                }
            }
            active.push_back(v);
        }
    }
    return model;
}

// Remove a state only if a competing state dominates its posterior odds
// uniformly over all still-possible configurations of its neighbors.
vector<vector<int>> supportedStates(const Model& model) {
    int size = model.unary.size();
    vector<vector<int>> states(size);
    deque<int> pending;
    vector<bool> queued(size, true);
    for (int v = 0; v < size; ++v) {
        states[v].resize(model.unary[v].size());
        iota(states[v].begin(), states[v].end(), 0);
        pending.push_back(v);
    }
    while (!pending.empty()) {
        int v = pending.front();
        pending.pop_front();
        queued[v] = false;
        if (states[v].size() < 2) continue;
        auto& candidates = states[v];
        for (int k = 0; k < int(candidates.size());) {
            int a = candidates[k];
            bool dominated = false;
            for (int b : candidates) {
                if (a == b) continue;
                double upper = model.unary[v][a] - model.unary[v][b];
                for (int edge : model.incident[v]) {
                    double best = -numeric_limits<double>::infinity();
                    for (int c : states[model.other(edge, v)]) {
                        best = max(best, model.interaction(edge, v, a, c)
                                             - model.interaction(edge, v, b, c));
                    }
                    upper += best;
                }
                if (upper < -21) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                ++k;
                continue;
            }
            candidates.erase(candidates.begin() + k);
            for (int edge : model.incident[v]) {
                int u = model.other(edge, v);
                if (!queued[u]) {
                    pending.push_back(u);
                    queued[u] = true;
                }
            }
        }
    }
    return states;
}

Model reduceModel(const Model& model, const vector<vector<int>>& states) {
    Model reduced(states.size());
    for (int v = 0; v < int(states.size()); ++v) {
        for (int a : states[v]) reduced.unary[v].push_back(model.unary[v][a]);
    }
    for (const auto& term : model.pairs) {
        int u = term.first, v = term.second;
        const auto& left = states[u];
        const auto& right = states[v];
        int width = model.unary[v].size();
        auto value = [&](int a, int b) { return term.get(a, b, width); };
        bool coupled = false;
        for (int a : left) {
            for (int b : right) {
                coupled |= abs(value(a, b) - value(a, right[0])
                               - value(left[0], b) + value(left[0], right[0])) > 1e-11;
            }
        }
        if (coupled) {
            auto& values = reduced.add(u, v).values;
            int index = 0;
            for (int a : left) for (int b : right) values[index++] = value(a, b);
        } else {
            for (int a = 0; a < int(left.size()); ++a) {
                reduced.unary[u][a] += value(left[a], right[0]);
            }
            for (int b = 0; b < int(right.size()); ++b) {
                reduced.unary[v][b] += value(left[0], right[b]) - value(left[0], right[0]);
            }
        }
    }
    for (auto& row : reduced.unary) {
        double top = *max_element(row.begin(), row.end());
        for (double& value : row) value -= top;
    }
    return reduced;
}

vector<vector<int>> components(const Model& model) {
    vector<vector<int>> result;
    vector<bool> seen(model.unary.size());
    for (int v = 0; v < int(seen.size()); ++v) {
        if (seen[v]) continue;
        result.push_back({v});
        seen[v] = true;
        auto& group = result.back();
        for (size_t i = 0; i < group.size(); ++i) {
            int u = group[i];
            for (int edge : model.incident[u]) {
                int next = model.other(edge, u);
                if (!seen[next]) {
                    group.push_back(next);
                    seen[next] = true;
                }
            }
        }
    }
    return result;
}

struct Bucket {
    vector<int> vars;
    vector<int> edges;
    vector<int> children;
    int entries = 0;
    Row conditional;
    Row message;
    Row separatorMass;
};

// Iterate the table of a bucket while projecting each entry into
// a factor whose dimensions are a subset of the bucket's dimensions.
template<class Function>
void project(const Model& model, const Bucket& bucket, const vector<int>& vars,
             Function use) {
    int dimensions = bucket.vars.size();
    vector<int> increment(dimensions), digit(dimensions), radix(dimensions);
    int stride = 1;
    for (int v : vars) {
        int position = find(bucket.vars.begin(), bucket.vars.end(), v) - bucket.vars.begin();
        increment[position] = stride;
        stride *= model.unary[v].size();
    }
    for (int k = 0; k < dimensions; ++k) radix[k] = model.unary[bucket.vars[k]].size();
    int index = 0;
    for (int entry = 0; entry < bucket.entries; ++entry) {
        use(entry, index);
        for (int k = 0; k < dimensions; ++k) {
            if (++digit[k] < radix[k]) {
                index += increment[k];
                break;
            }
            digit[k] = 0;
            index -= (radix[k] - 1) * increment[k];
        }
    }
}

bool exactMarginals(const Model& model, const vector<int>& group, Probabilities& result,
                    long long& workBudget) {
    constexpr int maxTable = 1048576;
    int count = group.size();
    vector<set<int>> neighbors(model.unary.size());
    vector<int> remaining = group;
    vector<int> rank(model.unary.size(), -1);
    vector<Bucket> buckets(count);
    for (int v : group) {
        for (int edge : model.incident[v]) neighbors[v].insert(model.other(edge, v));
    }

    // Greedily minimize the resulting table size. Plan the whole elimination
    // before allocating numerical tables.
    for (int step = 0; step < count; ++step) {
        int best = -1, entries = maxTable + 1;
        for (int v : remaining) {
            int product = model.unary[v].size();
            for (int u : neighbors[v]) {
                product *= model.unary[u].size();
                if (product > maxTable) break;
            }
            if (product < entries) {
                best = v;
                entries = product;
            }
        }
        if (best < 0) return false;
        auto& bucket = buckets[step];
        bucket.entries = entries;
        bucket.vars.push_back(best);
        bucket.vars.insert(bucket.vars.end(), neighbors[best].begin(), neighbors[best].end());
        rank[best] = step;
        remaining.erase(find(remaining.begin(), remaining.end(), best));
        for (int v : neighbors[best]) {
            neighbors[v].erase(best);
            for (int u : neighbors[best]) if (u != v) neighbors[v].insert(u);
        }
    }

    long long work = 0;
    for (int step = 0; step < count; ++step) {
        auto& bucket = buckets[step];
        int v = bucket.vars[0];
        sort(bucket.vars.begin() + 1, bucket.vars.end(),
             [&](int a, int b) { return rank[a] < rank[b]; });
        if (bucket.vars.size() > 1) buckets[rank[bucket.vars[1]]].children.push_back(step);
        for (int edge : model.incident[v]) {
            if (rank[model.other(edge, v)] > step) bucket.edges.push_back(edge);
        }
        work += static_cast<long long>(bucket.entries)
                * (3 + bucket.edges.size() + 2 * bucket.children.size());
    }
    if (group.size() > 1 && work > workBudget) return false;
    workBudget -= work;

    for (auto& bucket : buckets) {
        const auto& unary = model.unary[bucket.vars[0]];
        int states = unary.size();
        Row& table = bucket.conditional;
        table.resize(bucket.entries);
        for (int i = 0; i < bucket.entries; i += states) {
            copy(unary.begin(), unary.end(), table.begin() + i);
        }
        for (int edge : bucket.edges) {
            const auto& term = model.pairs[edge];
            project(model, bucket, {term.second, term.first},
                    [&](int i, int j) { table[i] += term.values[j]; });
        }
        for (int child : bucket.children) {
            auto& from = buckets[child];
            vector<int> separator(from.vars.begin() + 1, from.vars.end());
            project(model, bucket, separator,
                    [&](int i, int j) { table[i] += from.message[j]; });
            Row().swap(from.message);
        }

        auto& message = bucket.message;
        message.resize(bucket.entries / states);
        for (int i = 0; i < bucket.entries; i += states) {
            auto start = table.begin() + i;
            double top = *max_element(start, start + states);
            double sum = 0;
            for (int a = 0; a < states; ++a) {
                start[a] = exp(start[a] - top);
                sum += start[a];
            }
            message[i / states] = top + log(sum);
            for (int a = 0; a < states; ++a) start[a] /= sum;
        }
    }

    for (int step = count - 1; step >= 0; --step) {
        auto& bucket = buckets[step];
        int v = bucket.vars[0];
        int states = model.unary[v].size();
        auto& marginal = result[v];
        marginal.assign(states, 0);
        if (bucket.vars.size() == 1) bucket.separatorMass = {1};
        auto& joint = bucket.conditional;
        for (int i = 0; i < bucket.entries; i += states) {
            for (int a = 0; a < states; ++a) {
                joint[i + a] *= bucket.separatorMass[i / states];
                marginal[a] += joint[i + a];
            }
        }
        for (int child : bucket.children) {
            auto& to = buckets[child];
            vector<int> separator(to.vars.begin() + 1, to.vars.end());
            to.separatorMass.assign(to.entries / model.unary[to.vars[0]].size(), 0);
            project(model, bucket, separator,
                    [&](int i, int j) { to.separatorMass[j] += joint[i]; });
        }
        Row().swap(joint);
    }
    return true;
}

struct SamplingLink {
    int neighbor;
    Row byNeighborState;
};

struct Replica {
    vector<int> state;
    vector<Row> field;
    double energy = 0;
};

class TemperedSampler {
    const Model& model;
    const vector<int>& group;
    const vector<vector<int>>& reverse;
    vector<vector<SamplingLink>> links;
    mt19937_64 random{0x43bdc2f8923d2331ULL};

    double uniform() {
        return (random() >> 11) * 0x1.0p-53;
    }

    bool accept(double logOdds) {
        return logOdds >= 0 || uniform() < exp(logOdds);
    }

    static double distribution(const double* field, int states, double beta, double* weight) {
        double top = *max_element(field, field + states);
        double sum = 0;
        for (int a = 0; a < states; ++a) {
            weight[a] = exp(beta * (field[a] - top));
            sum += weight[a];
        }
        return sum;
    }

    int draw(const double* field, int states, double beta) {
        double weight[64];
        double pick = uniform() * distribution(field, states, beta, weight);
        for (int a = 0; a < states - 1; ++a) {
            pick -= weight[a];
            if (pick < 0) return a;
        }
        return states - 1;
    }

    void setState(Replica& chain, int v, int state) {
        int old = chain.state[v];
        if (old == state) return;
        chain.energy += chain.field[v][state] - chain.field[v][old];
        chain.state[v] = state;
        for (const auto& link : links[v]) {
            auto& field = chain.field[link.neighbor];
            int states = field.size();
            const double* previous = link.byNeighborState.data() + old * states;
            const double* next = link.byNeighborState.data() + state * states;
            for (int a = 0; a < states; ++a) field[a] += next[a] - previous[a];
        }
    }

    void updatePair(Replica& chain, int edge, double beta) {
        const auto& term = model.pairs[edge];
        int u = term.first, v = term.second;
        int oldU = chain.state[u], oldV = chain.state[v];
        const auto& left = chain.field[u];
        const auto& right = chain.field[v];
        int width = right.size(), index = 0;
        double field[64];
        for (int a = 0; a < int(left.size()); ++a) {
            double first = left[a] - term.get(a, oldV, width);
            for (int b = 0; b < width; ++b) {
                field[index++] = first + right[b] - term.get(oldU, b, width)
                                       + term.get(a, b, width);
            }
        }
        int choice = draw(field, index, beta);
        setState(chain, u, choice / width);
        setState(chain, v, choice % width);
    }

    // At fixed rupture sites and fixed circle occupancies, each movable
    // variable is a sign. A satisfied sign interaction can bind its two
    // endpoints into a joint flip, including when the coupling is negative.
    void flipCluster(Replica& chain, double beta) {
        int seed = group[random() % group.size()];
        int original = chain.state[seed];
        if (reverse[seed][original] < 0 || reverse[seed][original] == original) return;
        array<bool, 210> joined{};
        vector<int> members{seed};
        joined[seed] = true;
        double external = 0;
        for (size_t k = 0; k < members.size(); ++k) {
            int u = members[k], a = chain.state[u], flipped = reverse[u][a];
            external += model.unary[u][flipped] - model.unary[u][a];
            for (const auto& link : links[u]) {
                int v = link.neighbor;
                int b = chain.state[v], other = reverse[v][b];
                int width = chain.field[v].size();
                double old = link.byNeighborState[a * width + b];
                if (other < 0 || other == b) {
                    external += link.byNeighborState[flipped * width + b] - old;
                } else if (!joined[v] && old > 0 && !accept(-2 * beta * old)) {
                    joined[v] = true;
                    members.push_back(v);
                }
            }
        }
        if (accept(beta * external)) {
            for (int v : members) setState(chain, v, reverse[v][chain.state[v]]);
        }
    }

public:
    TemperedSampler(const Model& m, const vector<int>& variables,
                    const vector<vector<int>>& opposites)
        : model(m), group(variables), reverse(opposites), links(m.unary.size()) {
        for (int v : group) {
            for (int edge : model.incident[v]) {
                int u = model.other(edge, v);
                SamplingLink link{u, {}};
                for (int a = 0; a < int(model.unary[v].size()); ++a) {
                    for (int b = 0; b < int(model.unary[u].size()); ++b) {
                        link.byNeighborState.push_back(model.interaction(edge, v, a, b));
                    }
                }
                links[v].push_back(move(link));
            }
        }
    }

    void run(Probabilities& result) {
        constexpr int replicas = 12;
        array<double, replicas> beta{0, .012, .03, .060, .105, .17,
                                     .26, .37, .5, .65, .82, 1};
        vector<Replica> chains(replicas);
        vector<pair<double, int>> weightedEdges;
        int work = 0;
        for (int v : group) {
            result[v].assign(model.unary[v].size(), 0);
            work += 3 * model.unary[v].size();
            for (int id : model.incident[v]) {
                const auto& term = model.pairs[id];
                work += model.unary[model.other(id, v)].size();
                if (term.first == v) {
                    auto bounds = minmax_element(term.values.begin(), term.values.end());
                    weightedEdges.emplace_back(*bounds.second - *bounds.first, id);
                }
            }
        }
        sort(weightedEdges.rbegin(), weightedEdges.rend());
        vector<int> blockedEdges;
        vector<int> degree(model.unary.size());
        for (auto [strength, edge] : weightedEdges) {
            const auto& term = model.pairs[edge];
            if (strength < 0.2 || degree[term.first] >= 2 || degree[term.second] >= 2) continue;
            ++degree[term.first];
            ++degree[term.second];
            blockedEdges.push_back(edge);
        }
        for (auto& chain : chains) {
            chain.state.assign(model.unary.size(), 0);
            chain.field = model.unary;
            for (int v : group) {
                chain.energy += model.unary[v][0];
                for (const auto& link : links[v]) {
                    if (v < link.neighbor) chain.energy += link.byNeighborState[0];
                    auto& field = chain.field[link.neighbor];
                    for (int a = 0; a < int(field.size()); ++a) field[a] += link.byNeighborState[a];
                }
            }
            for (int v : group) setState(chain, v, random() % model.unary[v].size());
        }
        const int sweepWork = replicas * work;
        const int minimumSweeps = clamp(14000000 / sweepWork, 48, 110);
        const int sweeps = clamp(4500000 / sweepWork, minimumSweeps, 1200);
        const int burn = sweeps / 3;
        array<int, replicas - 1> accepted{};
        array<int, replicas - 1> proposed{};
        vector<int> order = group;
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            if (sweep % 4 == 0) shuffle(order.begin(), order.end(), random);
            for (int r = 0; r < replicas; ++r) {
                auto& chain = chains[r];
                for (int v : order) {
                    const auto& field = chain.field[v];
                    setState(chain, v, draw(field.data(), field.size(), beta[r]));
                }
                if (sweep % 3 == 0) {
                    for (int edge : blockedEdges) updatePair(chain, edge, beta[r]);
                }
                flipCluster(chain, beta[r]);
            }
            for (int r = sweep % 2; r + 1 < replicas; r += 2) {
                ++proposed[r];
                if (accept((beta[r + 1] - beta[r]) * (chains[r].energy - chains[r + 1].energy))) {
                    swap(chains[r], chains[r + 1]);
                    ++accepted[r];
                }
            }
            if (sweep < burn && (sweep + 1) % 24 == 0) {
                // Adjust temperature spacing during burn-in to help replicas
                // traverse intervals with low swap acceptance.
                array<double, replicas - 1> gap{};
                double sum = 0;
                for (int r = 0; r + 1 < replicas; ++r) {
                    double rate = double(accepted[r]) / proposed[r];
                    gap[r] = (beta[r + 1] - beta[r]) * exp(0.65 * (rate - .35));
                    sum += gap[r];
                }
                for (int r = 1; r + 1 < replicas; ++r) beta[r] = beta[r - 1] + gap[r - 1] / sum;
                accepted.fill(0);
                proposed.fill(0);
            }
            if (sweep >= burn) {
                for (int v : group) {
                    const auto& field = chains.back().field[v];
                    double weight[8];
                    double sum = distribution(field.data(), field.size(), 1, weight);
                    for (int a = 0; a < int(field.size()); ++a) result[v][a] += weight[a] / sum;
                }
            }
        }
    }
};

} // namespace

Probabilities infer(const Genome& g) {
    vector<vector<int>> opposite(g.paths.size() + g.chromosomes.size());
    const Model original = buildModel(g, opposite);
    const auto states = supportedStates(original);
    const Model model = reduceModel(original, states);
    Probabilities marginals(states.size());
    vector<vector<int>> reducedOpposite(states.size());
    for (int v = 0; v < int(states.size()); ++v) {
        for (int a : states[v]) {
            const auto& row = states[v];
            auto it = find(row.begin(), row.end(), opposite[v][a]);
            reducedOpposite[v].push_back(it == row.end() ? -1 : int(it - row.begin()));
        }
    }
    long long workBudget = 9000000;
    for (const auto& group : components(model)) {
        if (!exactMarginals(model, group, marginals, workBudget)) {
            TemperedSampler(model, group, reducedOpposite).run(marginals);
        }
    }
    Probabilities result(states.size());
    for (int v = 0; v < int(states.size()); ++v) {
        result[v].assign(original.unary[v].size(), 0);
        double sum = accumulate(marginals[v].begin(), marginals[v].end(), 0.0);
        for (int a = 0; a < int(states[v].size()); ++a) {
            result[v][states[v][a]] = marginals[v][a] / sum;
        }
    }
    return result;
}
