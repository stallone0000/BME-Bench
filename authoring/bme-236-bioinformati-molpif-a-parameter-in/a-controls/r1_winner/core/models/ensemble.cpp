// SPDX-License-Identifier: GPL-3.0-only
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace {
constexpr double impossible = -std::numeric_limits<double>::infinity();
constexpr int max_atoms = 14;
constexpr int particles = 8;

struct Random {
    uint64_t state = 0xd1b54a32d192ed03ULL;
    double uniform() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return ((state * 2685821657736338717ULL) >> 11) * 0x1.0p-53;
    }
};

int pop(int mask) { return __builtin_popcount(unsigned(mask)); }
int take(int &mask) {
    const int atom = __builtin_ctz(unsigned(mask));
    mask &= mask - 1;
    return atom;
}

template<class Function>
void by_trajectory(int h_count, int n, const Function &task) {
    if (n < 12 || h_count == 1) {
        for (int h=0; h<h_count; ++h) task(h);
        return;
    }
    std::atomic<int> next{0};
    auto worker = [&] {
        for (int h=next++; h<h_count; h=next++) task(h);
    };
    std::thread other(worker);
    worker();
    other.join();
}

using Assignment = std::array<int, max_atoms>;

struct Candidate {
    int h;
    Assignment atoms;
};

struct PathLaw {
    int n, full, states;
    const double *node, *link;
    std::vector<int> allowed;
    std::vector<double> suffix, forward;
    std::vector<int> count;
    double root = impossible;
    int paths = 0;

    PathLaw(int size, const double *nodes, const double *links)
        : n(size), full((1 << n) - 1), states((1 << (n-1))*n),
          node(nodes), link(links), allowed(n*n), suffix(states, impossible),
          forward(states), count(states) {
        for (int i = 1; i < n; ++i)
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    if (std::isfinite(step(i,a,b))) allowed[i*n+a] |= 1 << b;
        for (int a = 0; a < n; ++a) solve(1 << a, a);
        double best = impossible;
        for (int a = 0; a < n; ++a) {
            best = std::max(best, node[a] + suffix[index(1<<a,a)]);
            paths = std::min(12001, paths + std::max(0,count[index(1<<a,a)]));
        }
        if (!paths) return;
        double sum = 0;
        for (int a = 0; a < n; ++a) sum += std::exp(node[a] + suffix[index(1<<a,a)] - best);
        root = best + std::log(sum);
    }

    int index(int mask, int a) const {
        // Atom a is always present in its state's mask.
        int lower = (1 << a)-1;
        return ((mask & lower) | ((mask >> 1) & ~lower))*n+a;
    }
    double step(int i, int a, int b) const { return link[((i-1)*n+a)*n+b] + node[i*n+b]; }

    double solve(int mask, int a) {
        const int idx = index(mask,a);
        if (count[idx]) return suffix[idx];
        if (mask == full) {
            count[idx] = 1;
            return suffix[idx] = 0;
        }
        const int i = pop(mask);
        int choices = allowed[i*n+a] & ~mask;
        double best = impossible;
        double terms[max_atoms];
        int used = 0, total = 0;
        while (choices) {
            int b = take(choices), next = mask | (1<<b);
            double tail = solve(next,b);
            if (tail == impossible) continue;
            double term = step(i,a,b) + tail;
            best = std::max(best, term);
            terms[used++] = term;
            total = std::min(12001, total + count[index(next,b)]);
        }
        count[idx] = total ? total : -1;
        if (!used) return impossible;
        double sum = 0;
        for (int j=0; j<used; ++j) sum += std::exp(terms[j] - best);
        return suffix[idx] = best + std::log(sum);
    }

    // Invert the conditional CDF as the path is built.
    Assignment draw(double u) const {
        Assignment result{};
        int mask = 0, a = 0;
        for (int i = 0; i < n; ++i) {
            int choices = i ? allowed[i*n+a] & ~mask : full;
            double base = i ? suffix[index(mask,a)] : root;
            int selected = -1;
            double fraction = 0;
            while (choices) {
                int b = take(choices);
                double tail = suffix[index(mask | (1<<b),b)];
                if (tail == impossible) continue;
                double p = std::exp((i ? step(i,a,b) : node[b]) + tail - base);
                if (p == 0) continue;
                selected = b;
                fraction = u / p;
                if (u < p) break;
                u -= p;
            }
            a = selected;
            u = std::min(std::max(fraction,0.), std::nextafter(1.,0.));
            result[i] = a;
            mask |= 1<<a;
        }
        return result;
    }

    template<class Visitor>
    void enumerate(int mask, int a, double weight, Assignment &atoms, Visitor &visit) const {
        if (mask == full) {
            visit(atoms, weight);
            return;
        }
        int i = pop(mask);
        int choices = i ? allowed[i*n+a] & ~mask : full;
        while (choices) {
            int b = take(choices), next = mask | (1<<b);
            double tail = suffix[index(next,b)];
            if (tail == impossible) continue;
            double base = i ? suffix[index(mask,a)] : root;
            double term = (i ? step(i,a,b) : node[b]) + tail - base;
            atoms[i] = b;
            enumerate(next, b, weight*std::exp(term), atoms, visit);
        }
    }

    void marginals(double weight, const int *neighbors, double *mass, double *bonds) {
        // Store transitions once for reuse by the bond calculation.
        std::vector<int> offsets(states);
        std::vector<uint8_t> lengths(states);
        struct Edge { int next; double p; };
        std::vector<Edge> edges;
        for (int a=0; a<n; ++a)
            forward[index(1<<a,a)] = weight * std::exp(node[a]+suffix[index(1<<a,a)]-root);

        for (int mask=1; mask<=full; ++mask) {
            int i = pop(mask);
            int last = mask;
            while (last) {
                int a = take(last), idx = index(mask,a);
                offsets[idx] = edges.size();
                double f = forward[idx];
                if (f == 0) continue;
                mass[(i-1)*n+a] += f;
                if (mask == full) continue;
                int choices = allowed[i*n+a] & ~mask;
                while (choices) {
                    int b = take(choices), next = index(mask | (1<<b),b);
                    double p = std::exp(step(i,a,b)+suffix[next]-suffix[idx]);
                    if (p == 0) continue;
                    edges.push_back({next,p});
                    ++lengths[idx];
                    forward[next] += f*p;
                }
            }
        }

        // For target atom b, carry the probability that each earlier row
        // held a neighbor of b along states that have yet to assign b.
        if (std::none_of(neighbors, neighbors+n, [](int mask) { return mask != 0; })) return;
        std::vector<double> marked(states*n);
        // The total posterior flow through skipped states is bounded by 1e-9
        // per trajectory, even if a path visits more than one skipped state.
        const double cutoff = weight*1e-9 / states;
        for (int b=0; b<n; ++b) {
            if (!neighbors[b]) continue;
            std::fill(marked.begin(),marked.end(),0.);
            for (int mask=1; mask<full; ++mask) {
                if ((mask & (1<<b)) || !(mask & neighbors[b])) continue;
                int i = pop(mask), last = mask;
                while (last) {
                    int a = take(last), idx = index(mask,a);
                    if (forward[idx] <= cutoff) continue;
                    double *from = marked.data()+idx*n;
                    if (neighbors[b] & (1<<a)) from[i-1] = forward[idx];
                    for (int e=offsets[idx]; e<offsets[idx]+lengths[idx]; ++e) {
                        const Edge &edge = edges[e];
                        double *to = edge.next % n == b ? bonds+i*n : marked.data()+edge.next*n;
                        for (int j=0; j<i; ++j) to[j] += from[j]*edge.p;
                    }
                }
            }
        }
    }
};
} // namespace

extern "C" int infer(int h_count, int n, const double *node, const double *link,
                     const double *prior, const int *neighbors, double *mass,
                     double *bonds, int capacity, int *output) {
    std::vector<std::unique_ptr<PathLaw>> laws(h_count);
    by_trajectory(h_count,n,[&](int h) {
        laws[h] = std::make_unique<PathLaw>(n,node+h*n*n,link+h*(n-1)*n*n);
    });
    double top = impossible;
    for (int h=0; h<h_count; ++h) top = std::max(top,laws[h]->root+prior[h]);
    if (top == impossible) return 0;
    std::vector<double> weights(h_count);
    double norm = 0;
    for (int h=0; h<h_count; ++h) norm += weights[h] = std::exp(laws[h]->root+prior[h]-top);

    std::vector<Candidate> candidates;
    std::vector<std::vector<Candidate>> enumerated(h_count);
    std::vector<double> trajectory_bonds(h_count*n*n);
    Random random;
    int total_paths = 0;
    double allocation = 0;
    for (int h=0; h<h_count; ++h) {
        total_paths += laws[h]->paths;
        allocation += std::sqrt(weights[h]/norm);
    }
    by_trajectory(h_count,n,[&](int h) {
        auto &law = *laws[h];
        double w = weights[h]/norm;
        if (!law.paths || w == 0) return;
        double *local_bonds = trajectory_bonds.data()+h*n*n;
        if (law.paths <= 12000) {
            Assignment atoms{};
            auto visit = [&](const Assignment &a, double p) {
                for (int i=0; i<n; ++i) {
                    mass[(h*n+i)*n+a[i]] += p;
                    int adjacent = neighbors[a[i]];
                    for (int j=0; j<i; ++j)
                        if (adjacent & (1<<a[j])) local_bonds[i*n+j] += p;
                }
                if (total_paths <= capacity) enumerated[h].push_back({h,a});
            };
            law.enumerate(0,0,w,atoms,visit);
        } else {
            law.marginals(w,neighbors,mass+h*n*n,local_bonds);
        }
    });
    for (int h=0; h<h_count; ++h) {
        candidates.insert(candidates.end(),enumerated[h].begin(),enumerated[h].end());
        for (int i=0; i<n; ++i)
            for (int j=0; j<i; ++j) bonds[i*n+j] += trajectory_bonds[(h*n+i)*n+j];
    }
    for (int i=0; i<n; ++i)
        for (int j=0; j<i; ++j) bonds[j*n+i] = bonds[i*n+j];

    auto add = [&](int h, const Assignment &atoms) {
        for (const auto &c : candidates)
            if (c.h == h && c.atoms == atoms) return;
        if (candidates.size() < size_t(capacity)) candidates.push_back({h,atoms});
    };
    for (int h=0; total_paths > capacity && h<h_count; ++h) {
        const auto &law = *laws[h];
        if (!law.paths) continue;
        if (law.paths <= 16) {
            Assignment atoms{};
            auto visit = [&](const Assignment &a, double) { add(h,a); };
            law.enumerate(0,0,1,atoms,visit);
        } else {
            int quota = std::max(1, int((capacity-16*h_count)*std::sqrt(weights[h]/norm)/allocation));
            int draws = std::min(1400, 24 + 4*quota);
            size_t limit = candidates.size()+quota;
            for (int stride=1; stride<=4 && candidates.size()<limit; ++stride)
                for (int j=stride-1; j<draws && candidates.size()<limit; j+=4)
                    add(h,law.draw((j+random.uniform())/draws));
        }
    }
    for (int i=0; i<int(candidates.size()); ++i) {
        output[i*(n+1)] = candidates[i].h;
        std::copy_n(candidates[i].atoms.begin(),n,output+i*(n+1)+1);
    }
    return candidates.size();
}

namespace {
struct Compression {
    int m, n, k;
    const int *types;
    const double *type_cost, *unary;
    std::vector<double> dist;
    Random random;
    std::array<int,particles> selected{}, best{};
    std::vector<int> counts;
    double best_cost = std::numeric_limits<double>::infinity();

    Compression(int size, int atoms, int kinds, const int *labels, const double *loss,
                const double *norms)
        : m(size), n(atoms), k(kinds), types(labels), type_cost(loss), unary(norms),
          dist(m*m), counts(n*k) {}

    int channel(int c,int i) const { return i*k+types[c*n+i]; }
    double distance(int c,int d) const { return dist[c*m+d]; }
    void change(int c,int delta) {
        for (int i=0; i<n; ++i) counts[channel(c,i)] += delta;
    }
    double type_delta(int c) const {
        double value = 0;
        for (int i=0; i<n; ++i) {
            int j = channel(c,i);
            value += type_cost[9*j+counts[j]+1]-type_cost[9*j+counts[j]];
        }
        return value;
    }
    double add_cost(int c,int filled) const {
        double value = (filled+1)*unary[c];
        for (int j=0; j<filled; ++j) value -= distance(c,selected[j]);
        return value;
    }
    void record() {
        double value = 0;
        for (int j=0; j<particles; ++j) {
            value += particles*unary[selected[j]];
            for (int i=0; i<j; ++i) value -= distance(selected[j],selected[i]);
        }
        for (int j=0; j<n*k; ++j)
            value += type_cost[9*j+counts[j]]-type_cost[9*j];
        if (value < best_cost) {
            best = selected;
            best_cost = value;
        }
    }
    void exhaustive(int filled,int start,double value) {
        if (filled == particles) {
            if (value < best_cost) { best_cost = value; best = selected; }
            return;
        }
        for (int c=start; c<m; ++c) {
            double delta = (particles-filled-1)*unary[c]+add_cost(c,filled)+type_delta(c);
            selected[filled] = c;
            change(c,1);
            exhaustive(filled+1,c,value+delta);
            change(c,-1);
        }
    }

    bool singles() {
        bool changed = false;
        for (int j=0; j<particles; ++j) {
            int before = selected[j];
            change(before,-1);
            auto score = [&](int c) {
                double value = particles*unary[c]+type_delta(c);
                for (int i=0; i<particles; ++i)
                    if (i != j) value -= distance(c,selected[i]);
                return value;
            };
            int chosen = before;
            double lowest = score(before);
            for (int c=0; c<m; ++c) {
                double value = score(c);
                if (value < lowest-1e-10) { lowest = value; chosen = c; }
            }
            selected[j] = chosen;
            change(chosen,1);
            changed |= chosen != before;
        }
        return changed;
    }

    bool pairs(int shortlist) {
        double best_delta = -1e-9;
        int first = 0, second = 0, new_a = 0, new_b = 0;
        std::vector<std::pair<double,int>> ranking(m);
        for (int j=0; j<particles; ++j) {
            for (int l=j+1; l<particles; ++l) {
                int a = selected[j], b = selected[l];
                if (a > b) std::swap(a,b);
                bool seen = false;
                for (int u=0; u<=j; ++u)
                    for (int v=u+1; v<(u==j ? l : particles); ++v)
                        if (std::min(selected[u],selected[v]) == a &&
                            std::max(selected[u],selected[v]) == b) seen = true;
                if (seen) continue;
                change(a,-1);
                change(b,-1);
                auto score = [&](int c) {
                    double value = particles*unary[c]+type_delta(c);
                    for (int i=0; i<particles; ++i)
                        if (i != j && i != l) value -= distance(c,selected[i]);
                    return value;
                };
                auto interaction = [&](int c,int d) {
                    double value = -distance(c,d);
                    for (int i=0; i<n; ++i) {
                        int f = channel(c,i);
                        if (f == channel(d,i)) {
                            const double *table = type_cost+9*f+counts[f];
                            value += table[2]-2*table[1]+table[0];
                        }
                    }
                    return value;
                };
                double base = score(a)+score(b)+interaction(a,b);
                for (int c=0; c<m; ++c) ranking[c] = {score(c),c};
                if (shortlist < m)
                    std::nth_element(ranking.begin(),ranking.begin()+shortlist,ranking.end());
                for (int u=0; u<shortlist; ++u) {
                    auto [s,c] = ranking[u];
                    for (int v=0; v<=u; ++v) {
                        auto [t,d] = ranking[v];
                        double delta = s+t+interaction(c,d)-base;
                        if (delta < best_delta) {
                            best_delta = delta;
                            first = j;
                            second = l;
                            new_a = c;
                            new_b = d;
                        }
                    }
                }
                change(a,1);
                change(b,1);
            }
        }
        if (best_delta >= -1e-9) return false;
        change(selected[first],-1);
        change(selected[second],-1);
        selected[first] = new_a;
        selected[second] = new_b;
        change(new_a,1);
        change(new_b,1);
        return true;
    }

    void search() {
        if (m <= 12) {
            exhaustive(0,0,0.);
            return;
        }
        for (int trial=0; trial<12; ++trial) {
            std::fill(counts.begin(),counts.end(),0);
            int filled = 0;
            if (trial > 2) {
                selected = best;
                for (int j=0; j<particles; ++j)
                    std::swap(selected[j],selected[j+int(random.uniform()*(particles-j))]);
                filled = 3+trial%4;
                for (int j=0; j<filled; ++j) change(selected[j],1);
            }
            for (; filled<particles; ++filled) {
                int chosen = 0;
                double lowest = std::numeric_limits<double>::infinity();
                for (int c=0; c<m; ++c) {
                    double value = add_cost(c,filled) +
                        (filled+1)*type_delta(c)/particles;
                    if (trial) value += (trial%3+1)*0.06*random.uniform();
                    if (value < lowest) { lowest = value; chosen = c; }
                }
                selected[filled] = chosen;
                change(chosen,1);
            }
            for (int pass=0; pass<8 && singles(); ++pass) {}
            record();
            if (trial == 0 || trial == 5 || trial == 11) {
                selected = best;
                std::fill(counts.begin(),counts.end(),0);
                for (int c : selected) change(c,1);
                for (int pass=0; pass<4 && pairs(std::min(24,m)); ++pass)
                    for (int sweep=0; sweep<5 && singles(); ++sweep) {}
                record();
            }
        }
    }
};
} // namespace

extern "C" void compress(int m,int n,int k,int atom_count, const int *atoms,
                         const int *types,const int *row_graph,const double *atom_dist,
                         double bond_weight,const double *cost,const double *unary,
                         const int *incumbent,int *output) {
    Compression problem(m,n,k,types,cost,unary);
    for (int a=0; a<m; ++a) {
        for (int b=0; b<a; ++b) {
            double value = 0;
            for (int i=0; i<n; ++i) {
                value += atom_dist[atoms[a*n+i]*atom_count+atoms[b*n+i]];
                value += bond_weight*pop(row_graph[a*n+i]^row_graph[b*n+i]);
            }
            problem.dist[a*m+b] = problem.dist[b*m+a] = value;
        }
    }
    if (incumbent[0] >= 0) {
        std::copy_n(incumbent,particles,problem.selected.begin());
        for (int c : problem.selected) problem.change(c,1);
        problem.record();
        std::fill(problem.counts.begin(),problem.counts.end(),0);
    }
    problem.search();
    std::copy(problem.best.begin(),problem.best.end(),output);
}
