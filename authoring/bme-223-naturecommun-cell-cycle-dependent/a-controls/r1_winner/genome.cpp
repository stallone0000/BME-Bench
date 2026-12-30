#include "path.hpp"

namespace {
using Length = int64_t;
using Counts = array<Length, 6>;
using Dosage = array<double, 6>;
using Scores = array<double, 8>;

struct Piece {
    int interval, first, last;
    Length size() const { return abs(last - first) + 1LL; }
    int direction() const { return first <= last ? 1 : -1; }
};

vector<Piece> cut_arm(const vector<Piece>& arm, Length offset, bool longer) {
    vector<Piece> result;
    if (longer) result = arm;
    vector<Piece> suffix;
    for (Piece piece : arm) {
        const Length take = min(offset, piece.size());
        if (!longer && take > 0) {
            result.push_back({piece.interval, piece.first,
                              int(piece.first + (take - 1) * piece.direction())});
        }
        if (longer && take < piece.size()) {
            suffix.push_back({piece.interval, piece.last,
                              int(piece.first + take * piece.direction())});
        }
        offset -= take;
    }
    result.insert(result.end(), suffix.rbegin(), suffix.rend());
    return result;
}

struct Hit {
    int window, lo, hi;
};

struct History {
    double prior;
    vector<Counts> copies;
};

struct Derivative {
    vector<int> windows;
    vector<History> histories;
};

double binomial_half(int trials, int successes) {
    int coefficient = 1;
    for (int i = 1; i <= successes; ++i)
        coefficient = coefficient * (trials - i + 1) / i;
    return ldexp(double(coefficient), -trials);
}

Derivative make_derivative(const Genome& g, const path& p,
                           const array<const Chrom*, 23>& chrom,
                           const vector<vector<const Site*>>& sites,
                           const vector<vector<Hit>>& hits) {
    Derivative result;
    vector<int> local(g.windows.size(), -1);
    vector<Piece> whole, prefix, arm;
    vector<Length> offsets(g.intervals.size());
    Length arm_size = 0;
    bool past_centromere = false;
    for (size_t j = 0; j < p.nodes.size(); j += 2) {
        const int id = p.nodes[j] / 2;
        const Interval& x = g.intervals[id];
        const Chrom& c = *chrom[x.chr];
        const Piece piece{id, g.bp[p.nodes[j]].pos, g.bp[p.nodes[j + 1]].pos};
        whole.push_back(piece);
        for (const Hit& hit : hits[id]) {
            if (local[hit.window] >= 0) continue;
            local[hit.window] = result.windows.size();
            result.windows.push_back(hit.window);
        }
        if (!p.n_centromere) continue;
        if (past_centromere) {
            offsets[id] = arm_size;
            arm.push_back(piece);
            arm_size += piece.size();
        } else if (x.lo <= c.first && x.hi >= c.last) {
            past_centromere = true;
            const bool increasing = p.nodes[j] % 2 == 0;
            const int end = increasing ? c.last : c.first;
            prefix.push_back({id, piece.first, end});
            if (end != piece.last) {
                arm.push_back({id, end + (increasing ? 1 : -1), piece.last});
                arm_size += arm.back().size();
            }
        } else {
            prefix.push_back(piece);
        }
    }
    const size_t w = result.windows.size();
    auto add = [&](vector<Counts>& counts, const vector<Piece>& pieces, int cycle) {
        for (const Piece& piece : pieces) {
            const int hap = g.intervals[piece.interval].hap;
            const int lo = min(piece.first, piece.last), hi = max(piece.first, piece.last);
            for (const Hit& hit : hits[piece.interval]) {
                const int overlap = max(0, min(hi, hit.hi) - max(lo, hit.lo) + 1);
                counts[local[hit.window]][2 * cycle + hap] += overlap;
            }
        }
    };
    if (p.n_centromere) {
        vector<Counts> fixed(w);
        for (int t = 0; t < 3; ++t) add(fixed, prefix, t);
        double total_weight = 0;
        for (const Site* site : sites[p.id]) total_weight += site->weight;
        for (const Site* site : sites[p.id]) {
            const int id = site->interval;
            const Interval& x = g.intervals[id];
            const Chrom& c = *chrom[x.chr];
            const bool increasing = [&] {
                for (size_t j = 0; j < p.nodes.size(); j += 2)
                    if (p.nodes[j] / 2 == id) return p.nodes[j] % 2 == 0;
                return true;
            }();
            const bool centromeric = x.lo <= c.first && x.hi >= c.last;
            const int first = increasing ? (centromeric ? c.last + 1 : x.lo)
                                         : (centromeric ? c.first - 1 : x.hi);
            const Length b = offsets[id] + (increasing ? site->after - first + 1
                                                        : first - site->after);
            for (int b1 = 0; b1 < 2; ++b1) {
                const auto arm1 = cut_arm(arm, b, b1);
                const Length len1 = b1 ? 2 * arm_size - b : b;
                auto copies1 = fixed;
                add(copies1, arm1, 0);
                const Length cut2 = len1 * g.q2 / 100;
                for (int b2 = 0; b2 < 2; ++b2) {
                    const auto arm2 = cut_arm(arm1, cut2, b2);
                    const Length len2 = b2 ? 2 * len1 - cut2 : cut2;
                    auto copies2 = copies1;
                    add(copies2, arm2, 1);
                    const Length cut3 = len2 * g.q3 / 100;
                    for (int b3 = 0; b3 < 2; ++b3) {
                        auto copies3 = copies2;
                        add(copies3, cut_arm(arm2, cut3, b3), 2);
                        result.histories.push_back({site->weight / (8 * total_weight),
                                                    move(copies3)});
                    }
                }
            }
        }
    } else {
        vector<Counts> single(w);
        add(single, whole, 0);
        const int unit = p.is_circle ? 1 : 2;
        for (int i = 0; i <= 2 / unit; ++i) {
            for (int j = 0; j <= 2 * i; ++j) {
                for (int k = 0; k <= 2 * j; ++k) {
                    const double prior = binomial_half(2 / unit, i)
                                       * binomial_half(2 * i, j)
                                       * binomial_half(2 * j, k);
                    vector<Counts> copies(w);
                    for (size_t l = 0; l < w; ++l)
                        for (int h = 0; h < 2; ++h) {
                            copies[l][h] = unit * i * single[l][h];
                            copies[l][2 + h] = unit * j * single[l][h];
                            copies[l][4 + h] = unit * k * single[l][h];
                        }
                    result.histories.push_back({prior, move(copies)});
                }
            }
        }
    }
    return result;
}

struct Observation {
    double total, contrast, inv_st, inv_sc;
    explicit Observation(const Window& w)
        : total(w.total), contrast(w.contrast), inv_st(1 / w.st), inv_sc(1 / w.sc) {}

    array<double, 2> scores(double mean_total, double mean_contrast) const {
        const double t = (total - mean_total) * inv_st;
        const double c0 = (contrast - mean_contrast) * inv_sc;
        const double c1 = (contrast + mean_contrast) * inv_sc;
        return {-0.5 * (t * t + c0 * c0), -0.5 * (t * t + c1 * c1)};
    }
};

struct AssayWindow {
    Dosage base{};
    vector<vector<Dosage>> effects;
    Observation early;
    array<Observation, 2> late;

    AssayWindow(const Window& e, const array<Window, 2>& l)
        : early(e), late{Observation(l[0]), Observation(l[1])} {
        base[0] = -2;
    }

    void add_scores(const Dosage& d, Scores& out) const {
        const auto e = early.scores(d[0], d[1]);
        const double b = 1 + d[2], a = 1 + d[4];
        constexpr double log_three = 1.0986122886681096914;
        const double log_b = log(b) - log_three, log_a = log(a) - log_three;
        const double contrast_b = d[3] / b, contrast_a = d[5] / a;
        const auto b0 = late[0].scores(log_b, contrast_b);
        const auto b1 = late[1].scores(log_b, contrast_b);
        const auto a0 = late[0].scores(log_a, contrast_a);
        const auto a1 = late[1].scores(log_a, contrast_a);
        for (int phase = 0; phase < 4; ++phase) {
            const int l = phase % 2;
            out[phase] += e[phase / 2] + b0[l] + a1[l];
            out[4 + phase] += e[phase / 2] + b1[l] + a0[l];
        }
    }
};

Dosage assay_dosage(const Counts& d, double inv_width) {
    const Length b0 = 2 * d[0] - d[2], b1 = 2 * d[1] - d[3];
    return {(d[0] + d[1]) * inv_width, (d[0] - d[1]) * inv_width,
            (b0 + b1) * inv_width, (b0 - b1) * inv_width,
            (d[4] + d[5]) * inv_width, (d[4] - d[5]) * inv_width};
}

struct Group {
    int chromosome;
    vector<int> vars;
    vector<int> windows;
    vector<size_t> strides;
    vector<Scores> table;
    size_t size = 1;
};

struct Model {
    int paths, chromosomes, order;
    vector<vector<double>> prior;
    vector<vector<double>> log_prior;
    vector<vector<int>> labels;
    vector<vector<double>> label_prior;
    vector<AssayWindow> windows;
    vector<Group> groups;

    explicit Model(const Genome& g)
        : paths(g.paths.size()), chromosomes(g.chromosomes.size()),
          order(paths + chromosomes), prior(order + 1), log_prior(order + 1),
          labels(paths), label_prior(paths) {
        array<const Chrom*, 23> chrom{};
        array<int, 23> chrom_index{};
        for (int c = 0; c < chromosomes; ++c) {
            const Chrom& x = g.chromosomes[c];
            chrom[x.id] = &x;
            chrom_index[x.id] = c;
            for (int e = 0; e < 2; ++e)
                for (int l = 0; l < 2; ++l)
                    prior[paths + c].push_back((e ? x.flip : 1 - x.flip)
                          * (e == l ? 1 - g.phase_switch : g.phase_switch));
        }
        prior[order] = {1 - g.swap_prior, g.swap_prior};
        vector<vector<int>> scope(g.windows.size());
        for (size_t w = 0; w < g.windows.size(); ++w)
            windows.emplace_back(g.windows[w], g.late[w]);
        vector<vector<Hit>> hits(g.intervals.size());
        for (size_t i = 0; i < g.intervals.size(); ++i) {
            const Interval& x = g.intervals[i];
            for (size_t w = 0; w < g.windows.size(); ++w) {
                const Window& y = g.windows[w];
                const int lo = max(x.lo, y.lo), hi = min(x.hi, y.hi);
                if (x.chr == y.chr && lo <= hi) hits[i].push_back({int(w), lo, hi});
            }
        }
        vector<vector<const Site*>> sites(paths);
        for (const Site& s : g.sites) sites[g.bp[2 * s.interval].path_ID].push_back(&s);

        for (int p = 0; p < paths; ++p) {
            const Derivative d = make_derivative(g, g.paths[p], chrom, sites, hits);
            // Merge histories only when every observed homolog count agrees.
            // Keep the original labels for splitting the posterior mass afterward.
            vector<int> representatives;
            for (size_t i = 0; i < d.histories.size(); ++i) {
                const History& h = d.histories[i];
                size_t state = 0;
                while (state < representatives.size() &&
                       d.histories[representatives[state]].copies != h.copies) ++state;
                if (state == representatives.size()) {
                    representatives.push_back(i);
                    prior[p].push_back(0);
                }
                labels[p].push_back(state);
                prior[p][state] += h.prior;
                label_prior[p].push_back(h.prior);
            }
            for (size_t j = 0; j < d.windows.size(); ++j) {
                const int w = d.windows[j];
                const Counts& fixed = d.histories.front().copies[j];
                const double inv = 1.0 / (g.windows[w].hi - g.windows[w].lo + 1);
                const auto base = assay_dosage(fixed, inv);
                for (int k = 0; k < 6; ++k) windows[w].base[k] += base[k];
                vector<Dosage> effects;
                bool varies = false;
                for (int i : representatives) {
                    Counts delta;
                    for (int k = 0; k < 6; ++k) delta[k] = d.histories[i].copies[j][k] - fixed[k];
                    varies |= d.histories[i].copies[j] != fixed;
                    effects.push_back(assay_dosage(delta, inv));
                }
                if (varies) {
                    scope[w].push_back(p);
                    windows[w].effects.push_back(move(effects));
                }
            }
        }
        map<pair<int, vector<int>>, vector<int>> grouped;
        for (size_t w = 0; w < windows.size(); ++w)
            grouped[{chrom_index[g.windows[w].chr], move(scope[w])}].push_back(w);
        for (auto& [key, indices] : grouped) {
            Group group;
            group.chromosome = key.first;
            group.vars = key.second;
            group.windows = move(indices);
            for (int v : group.vars) {
                group.strides.push_back(group.size);
                const size_t states = prior[v].size();
                if (group.size > numeric_limits<size_t>::max() / states)
                    group.size = numeric_limits<size_t>::max();
                else
                    group.size *= states;
            }
            groups.push_back(move(group));
        }
        for (int v = 0; v <= order; ++v)
            for (double mass : prior[v]) log_prior[v].push_back(log(mass));
    }

    void build_table(Group& group) const {
        group.table.resize(group.size);
        for (int w : group.windows) {
            const auto& window = windows[w];
            auto visit = [&](auto&& self, int j, size_t index, Dosage d) -> void {
                if (j < 0) {
                    window.add_scores(d, group.table[index]);
                    return;
                }
                for (size_t s = 0; s < window.effects[j].size(); ++s) {
                    Dosage next;
                    for (int k = 0; k < 6; ++k) next[k] = d[k] + window.effects[j][s][k];
                    self(self, j - 1, index + s * group.strides[j], next);
                }
            };
            visit(visit, int(group.vars.size()) - 1, 0, window.base);
        }
    }
};

struct Factor {
    vector<int> vars;
    vector<double> values;
};

struct Bucket {
    vector<int> vars;
    vector<int> factors;
    vector<int> children;
    size_t size;
    int message = -1;
    vector<double> conditional;
    vector<double> separator;
};

size_t state_count(const Model& m, const vector<int>& vars, size_t limit) {
    size_t count = 1;
    for (int v : vars) {
        if (count > limit / m.prior[v].size()) return limit + 1;
        count *= m.prior[v].size();
    }
    return count;
}

vector<Bucket> plan_elimination(const Model& m, vector<Factor>& factors) {
    constexpr size_t table_budget = 260000;
    constexpr size_t clique_budget = 2200000;
    size_t table_work = 0;
    for (const Group& group : m.groups) {
        if (group.size > (table_budget - table_work) / group.windows.size()) return {};
        table_work += group.size * group.windows.size();
        vector<int> vars = group.vars;
        vars.push_back(m.paths + group.chromosome);
        vars.push_back(m.order);
        factors.push_back({move(vars), {}});
    }
    for (int v = 0; v <= m.order; ++v) factors.push_back({{v}, {}});
    vector<int> active(factors.size());
    iota(active.begin(), active.end(), 0);
    vector<Bucket> plan;
    vector<int> producer(factors.size(), -1);
    vector<bool> eliminated(m.order + 1);
    size_t work = 0;
    for (int step = 0; step <= m.order; ++step) {
        vector<vector<int>> incident(m.order + 1);
        for (int f : active)
            for (int v : factors[f].vars) incident[v].push_back(f);
        Bucket best;
        best.size = clique_budget + 1;
        vector<int> seen(m.order + 1, -1);
        int chosen = -1;
        for (int v = 0; v <= m.order; ++v) {
            if (eliminated[v]) continue;
            vector<int> vars{v};
            seen[v] = v;
            for (int f : incident[v])
                for (int u : factors[f].vars)
                    if (seen[u] != v) {
                        seen[u] = v;
                        vars.push_back(u);
                    }
            const size_t size = state_count(m, vars, best.size - 1);
            if (size < best.size) {
                best.size = size;
                best.vars = move(vars);
                chosen = v;
            }
        }
        if (chosen < 0 || best.size > (clique_budget - work) / (incident[chosen].size() + 1))
            return {};
        work += best.size * (incident[chosen].size() + 1);
        eliminated[chosen] = true;
        best.factors = move(incident[chosen]);
        for (int f : best.factors)
            if (producer[f] >= 0) best.children.push_back(producer[f]);
        active.erase(remove_if(active.begin(), active.end(), [&](int f) {
            const auto& vars = factors[f].vars;
            return find(vars.begin(), vars.end(), chosen) != vars.end();
        }), active.end());
        if (best.vars.size() > 1) {
            best.message = factors.size();
            active.push_back(best.message);
            producer.push_back(plan.size());
            factors.push_back({vector<int>(best.vars.begin() + 1, best.vars.end()), {}});
        }
        plan.push_back(move(best));
    }
    return plan;
}

// Visit each assignment of the larger scope, tracking its index in the smaller scope.
template<class Visit>
void project(const Model& m, const vector<int>& large, const vector<int>& small,
             size_t size, Visit visit) {
    vector<size_t> strides(large.size()), radix(large.size()), digit(large.size());
    size_t stride = 1;
    for (int v : small) {
        const size_t position = find(large.begin(), large.end(), v) - large.begin();
        strides[position] = stride;
        stride *= m.prior[v].size();
    }
    for (size_t j = 0; j < large.size(); ++j) radix[j] = m.prior[large[j]].size();
    size_t index = 0;
    for (size_t i = 0; i < size; ++i) {
        visit(i, index);
        for (size_t j = 0; j < large.size(); ++j) {
            if (++digit[j] < radix[j]) {
                index += strides[j];
                break;
            }
            digit[j] = 0;
            index -= strides[j] * (radix[j] - 1);
        }
    }
}

Probabilities exact(Model& m, vector<Factor>& factors, vector<Bucket>& plan) {
    for (size_t f = 0; f < m.groups.size(); ++f) {
        Group& group = m.groups[f];
        m.build_table(group);
        auto& values = factors[f].values;
        values.resize(8 * group.size);
        for (size_t a = 0; a < group.size; ++a)
            for (int s = 0; s < 8; ++s)
                values[a + s * group.size] = group.table[a][s];
        vector<Scores>().swap(group.table);
    }
    for (int v = 0; v <= m.order; ++v)
        factors[m.groups.size() + v].values = m.log_prior[v];
    for (Bucket& bucket : plan) {
        vector<double>& joint = bucket.conditional;
        joint.resize(bucket.size);
        for (int f : bucket.factors) {
            const Factor& factor = factors[f];
            project(m, bucket.vars, factor.vars, bucket.size, [&](size_t i, size_t j) {
                joint[i] += factor.values[j];
            });
        }
        const size_t states = m.prior[bucket.vars.front()].size();
        vector<double> message(bucket.size / states);
        for (size_t j = 0; j < message.size(); ++j) {
            const auto first = joint.begin() + j * states;
            const double peak = *max_element(first, first + states);
            double sum = 0;
            for (size_t s = 0; s < states; ++s) {
                first[s] = exp(first[s] - peak);
                sum += first[s];
            }
            for (size_t s = 0; s < states; ++s) first[s] /= sum;
            message[j] = peak + log(sum);
        }
        if (bucket.message >= 0) factors[bucket.message].values = move(message);
        else bucket.separator = {1};
    }
    Probabilities posterior(m.order + 1);
    // Propagate separator marginals back down the elimination tree.
    for (auto it = plan.rbegin(); it != plan.rend(); ++it) {
        Bucket& bucket = *it;
        const int v = bucket.vars.front();
        const size_t states = m.prior[v].size();
        auto& row = posterior[v];
        row.resize(states);
        auto& joint = bucket.conditional;
        for (size_t i = 0; i < bucket.size; ++i) {
            joint[i] *= bucket.separator[i / states];
            row[i % states] += joint[i];
        }
        for (int child_index : bucket.children) {
            Bucket& child = plan[child_index];
            const auto& vars = factors[child.message].vars;
            auto& mass = child.separator;
            mass.resize(factors[child.message].values.size());
            project(m, bucket.vars, vars, bucket.size, [&](size_t i, size_t j) {
                mass[j] += joint[i];
            });
        }
    }
    return posterior;
}

double log_sum(const double* scores, int size) {
    const double peak = *max_element(scores, scores + size);
    double sum = 0;
    for (int i = 0; i < size; ++i) sum += exp(scores[i] - peak);
    return peak + log(sum);
}

array<double, 2> phase_evidence(const Model& m, int c, const Scores& score, double beta) {
    Scores weighted;
    for (int s = 0; s < 8; ++s)
        weighted[s] = beta * score[s] + m.log_prior[m.paths + c][s % 4];
    return {log_sum(weighted.data(), 4), log_sum(weighted.data() + 4, 4)};
}

struct Chain {
    vector<int> state;
    vector<Scores> scores;
    vector<Scores> group_scores;
    vector<size_t> index;
    vector<Dosage> dosage;
};

array<double, 2> order_evidence(const Model& m, const vector<Scores>& scores, double beta) {
    array<double, 2> result{m.log_prior[m.order][0], m.log_prior[m.order][1]};
    for (int c = 0; c < m.chromosomes; ++c) {
        const auto term = phase_evidence(m, c, scores[c], beta);
        result[0] += term[0];
        result[1] += term[1];
    }
    return result;
}

double evidence(const Model& m, const Chain& chain, double beta) {
    const auto values = order_evidence(m, chain.scores, beta);
    return log_sum(values.data(), 2);
}

Probabilities sample(Model& m) {
    struct Link { int group; size_t position, stride; };
    vector<vector<Link>> links(m.paths);
    vector<vector<int>> chromosomes(m.paths);
    size_t work_per_sweep = 0, cached_work = 0;
    for (size_t i = 0; i < m.groups.size(); ++i) {
        Group& group = m.groups[i];
        if (group.size <= (90000 - cached_work) / group.windows.size()) {
            m.build_table(group);
            cached_work += group.size * group.windows.size();
        }
        for (size_t j = 0; j < group.vars.size(); ++j) {
            const int v = group.vars[j];
            links[v].push_back({int(i), j, group.strides[j]});
            auto& cs = chromosomes[v];
            if (cs.empty() || cs.back() != group.chromosome) cs.push_back(group.chromosome);
            work_per_sweep += m.prior[v].size()
                * (group.table.empty() ? 3 * group.windows.size() : 1);
        }
    }

    mt19937_64 rng(0xe742ab76009c21ULL);
    auto uniform = [&] { return generate_canonical<double, 53>(rng); };
    auto draw = [&](const double* mass, int n, double total) {
        double pick = uniform() * total;
        for (int i = 0; i < n - 1; ++i) {
            pick -= mass[i];
            if (pick < 0) return i;
        }
        return n - 1;
    };
    auto changed_scores = [&](Chain& chain, const Link& link, int old, int next, bool commit) {
        const Group& group = m.groups[link.group];
        if (!group.table.empty()) {
            const size_t index = chain.index[link.group] - link.stride * old + link.stride * next;
            if (commit) chain.index[link.group] = index;
            return group.table[index];
        }
        Scores result{};
        for (int w : group.windows) {
            const AssayWindow& window = m.windows[w];
            const auto& effects = window.effects[link.position];
            Dosage d;
            for (int k = 0; k < 6; ++k)
                d[k] = chain.dosage[w][k] + (effects[next][k] - effects[old][k]);
            window.add_scores(d, result);
            if (commit) chain.dosage[w] = d;
        }
        return result;
    };
    // Integrate out both phase bits and the global order at each temperature.
    constexpr array<double, 5> beta{1, 0.62, 0.32, 0.13, 0.035};
    array<Chain, beta.size()> chains;
    for (Chain& chain : chains) {
        for (int v = 0; v < m.paths; ++v)
            chain.state.push_back(draw(m.prior[v].data(), m.prior[v].size(), 1));
        chain.scores.resize(m.chromosomes);
        chain.dosage.resize(m.windows.size());
        for (const Group& group : m.groups) {
            size_t index = 0;
            Scores score{};
            if (!group.table.empty()) {
                for (size_t j = 0; j < group.vars.size(); ++j)
                    index += group.strides[j] * chain.state[group.vars[j]];
                score = group.table[index];
            } else {
                for (int w : group.windows) {
                    const AssayWindow& window = m.windows[w];
                    Dosage& d = chain.dosage[w];
                    d = window.base;
                    for (size_t j = 0; j < group.vars.size(); ++j) {
                        const auto& extra = window.effects[j][chain.state[group.vars[j]]];
                        for (int k = 0; k < 6; ++k) d[k] += extra[k];
                    }
                    window.add_scores(d, score);
                }
            }
            chain.index.push_back(index);
            chain.group_scores.push_back(score);
            for (int s = 0; s < 8; ++s) chain.scores[group.chromosome][s] += score[s];
        }
    }
    auto set_state = [&](Chain& chain, int v, int chosen) {
        const int old = chain.state[v];
        if (chosen == old) return;
        chain.state[v] = chosen;
        for (const Link& link : links[v]) {
            const int i = link.group;
            Scores& total = chain.scores[m.groups[i].chromosome];
            const Scores next = changed_scores(chain, link, old, chosen, true);
            for (int s = 0; s < 8; ++s) total[s] += next[s] - chain.group_scores[i][s];
            chain.group_scores[i] = next;
        }
    };
    vector<int> coupled_groups;
    for (size_t i = 0; i < m.groups.size(); ++i)
        if (m.groups[i].vars.size() >= 2) coupled_groups.push_back(i);

    Probabilities posterior(m.order + 1);
    for (int v = 0; v <= m.order; ++v) posterior[v].resize(m.prior[v].size());
    vector<int> variables;
    for (int v = 0; v < m.paths; ++v) {
        if (!links[v].empty()) variables.push_back(v);
        else posterior[v] = m.prior[v];
    }

    const int sweeps = clamp(int(420000 / max(size_t(1), work_per_sweep)), 12, 320);
    const int burn = sweeps / 3;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        shuffle(variables.begin(), variables.end(), rng);
        for (size_t r = 0; r < chains.size(); ++r) {
            Chain& chain = chains[r];
            const bool accumulate = r == 0 && sweep >= burn;
            for (int v : variables) {
                const int n = m.prior[v].size(), old = chain.state[v];
                const auto& adjacent = links[v];
                array<Scores, 7> base{}, tested{};
                for (int c = 0; c < m.chromosomes; ++c) base[c] = chain.scores[c];
                for (const Link& link : adjacent) {
                    const int i = link.group, c = m.groups[i].chromosome;
                    for (int s = 0; s < 8; ++s) base[c][s] -= chain.group_scores[i][s];
                }
                array<double, 2> fixed{m.log_prior[m.order][0], m.log_prior[m.order][1]};
                const auto& touched = chromosomes[v];
                for (int c = 0; c < m.chromosomes; ++c) {
                    if (binary_search(touched.begin(), touched.end(), c)) continue;
                    const auto term = phase_evidence(m, c, base[c], beta[r]);
                    fixed[0] += term[0];
                    fixed[1] += term[1];
                }
                array<double, 35> masses;
                for (int k = 0; k < n; ++k) {
                    for (int c : touched) tested[c] = base[c];
                    for (const Link& link : adjacent) {
                        const int i = link.group;
                        const Group& group = m.groups[i];
                        const auto term = k == old ? chain.group_scores[i] :
                            changed_scores(chain, link, old, k, false);
                        for (int s = 0; s < 8; ++s) tested[group.chromosome][s] += term[s];
                    }
                    auto order = fixed;
                    for (int c : touched) {
                        const auto term = phase_evidence(m, c, tested[c], beta[r]);
                        order[0] += term[0];
                        order[1] += term[1];
                    }
                    masses[k] = m.log_prior[v][k] + log_sum(order.data(), 2);
                }
                const double peak = *max_element(masses.begin(), masses.begin() + n);
                double sum = 0;
                for (int k = 0; k < n; ++k) {
                    masses[k] = exp(masses[k] - peak);
                    sum += masses[k];
                }
                if (accumulate)
                    for (int k = 0; k < n; ++k) posterior[v][k] += masses[k] / sum;
                set_state(chain, v, draw(masses.data(), n, sum));
            }
            // A paired proposal can transfer dosage between paths in the same window.
            if (!coupled_groups.empty()) {
                const auto& vars = m.groups[coupled_groups[rng() % coupled_groups.size()]].vars;
                const size_t i = rng() % vars.size();
                const size_t j = (i + 1 + rng() % (vars.size() - 1)) % vars.size();
                const int v = vars[i], u = vars[j];
                const int old_v = chain.state[v], old_u = chain.state[u];
                const int nv = m.prior[v].size(), nu = m.prior[u].size();
                const bool exchange = nv == nu && uniform() < 0.5;
                const int new_v = exchange ? old_u : draw(m.prior[v].data(), nv, 1);
                const int new_u = exchange ? old_v : draw(m.prior[u].data(), nu, 1);
                double ratio = -evidence(m, chain, beta[r]);
                if (exchange)
                    ratio += m.log_prior[v][new_v] + m.log_prior[u][new_u]
                           - m.log_prior[v][old_v] - m.log_prior[u][old_u];
                set_state(chain, v, new_v);
                set_state(chain, u, new_u);
                ratio += evidence(m, chain, beta[r]);
                if (log(uniform()) >= ratio) {
                    set_state(chain, u, old_u);
                    set_state(chain, v, old_v);
                }
            }
        }

        for (size_t r = sweep % 2; r + 1 < chains.size(); r += 2) {
            const Chain& a = chains[r];
            const Chain& b = chains[r + 1];
            const double ratio = evidence(m, a, beta[r + 1]) + evidence(m, b, beta[r])
                               - evidence(m, a, beta[r]) - evidence(m, b, beta[r + 1]);
            if (log(uniform()) < ratio) swap(chains[r], chains[r + 1]);
        }
        if (sweep >= burn) {
            const auto& score = chains.front().scores;
            const auto order = order_evidence(m, score, 1);
            const double normalizer = log_sum(order.data(), 2);
            for (int c = 0; c < m.chromosomes; ++c) {
                const auto phase = phase_evidence(m, c, score[c], 1);
                for (int s = 0; s < 8; ++s) {
                    const int h = s / 4, p = s % 4;
                    posterior[m.paths + c][p] += exp(order[h] - normalizer + score[c][s]
                                                     + m.log_prior[m.paths + c][p] - phase[h]);
                }
            }
        }
    }
    return posterior;
}

void normalize(vector<double>& row) {
    const double sum = accumulate(row.begin(), row.end(), 0.0);
    for (double& probability : row) probability /= sum;
}

} // namespace

Probabilities infer(const Genome& g) {
    Model model(g);
    vector<Factor> factors;
    auto plan = plan_elimination(model, factors);
    auto posterior = plan.empty() ? sample(model) : exact(model, factors, plan);
    Probabilities result(model.order);
    for (int v = 0; v < model.paths; ++v) {
        auto& row = result[v];
        for (size_t i = 0; i < model.labels[v].size(); ++i) {
            const int s = model.labels[v][i];
            row.push_back(posterior[v][s] * (model.label_prior[v][i] / model.prior[v][s]));
        }
        normalize(row);
    }
    for (int v = model.paths; v < model.order; ++v) {
        result[v] = move(posterior[v]);
        normalize(result[v]);
    }
    return result;
}
