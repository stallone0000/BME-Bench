cat > core/models/ensemble.cpp <<'EOF'
// SPDX-License-Identifier: GPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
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

using Assignment = std::array<int, max_atoms>;

struct Candidate {
    int h;
    Assignment atoms;
};

struct PathLaw {
    int n, full;
    const double *node, *link;
    std::vector<int> allowed;
    std::vector<double> suffix, forward;
    std::vector<int> count;
    double root = impossible;
    int paths = 0;

    PathLaw(int size, const double *nodes, const double *links)
        : n(size), full((1 << n) - 1), node(nodes), link(links),
          allowed(n*n), suffix((full+1)*n, impossible), forward((full+1)*n),
          count((full+1)*n) {
        for (int i = 1; i < n; ++i)
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    if (std::isfinite(step(i,a,b))) allowed[i*n+a] |= 1 << b;
        for (int a = 0; a < n; ++a) solve(1 << a, a);
        double best = impossible;
        for (int a = 0; a < n; ++a) {
            best = std::max(best, node[a] + suffix[index(1<<a,a)]);
            paths = std::min(12001, paths + count[index(1<<a,a)]);
        }
        if (!paths) return;
        double sum = 0;
        for (int a = 0; a < n; ++a) sum += std::exp(node[a] + suffix[index(1<<a,a)] - best);
        root = best + std::log(sum);
    }

    int index(int mask, int a) const { return mask*n+a; }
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
        std::vector<int> offsets((full+1)*n+1);
        struct Edge { int next; double p; };
        std::vector<Edge> edges;
        for (int a=0; a<n; ++a)
            forward[index(1<<a,a)] = weight * std::exp(node[a]+suffix[index(1<<a,a)]-root);

        for (int mask=1; mask<=full; ++mask) {
            int i = pop(mask);
            for (int a=0; a<n; ++a) {
                int idx = index(mask,a);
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
                    forward[next] += f*p;
                }
            }
        }
        offsets.back() = edges.size();

        // For target atom b, carry the probability that each earlier row
        // held a neighbor of b along states that have yet to assign b.
        std::vector<double> marked((full+1)*n*n);
        for (int b=0; b<n; ++b) {
            if (!neighbors[b]) continue;
            std::fill(marked.begin(),marked.end(),0.);
            for (int mask=1; mask<full; ++mask) {
                if ((mask & (1<<b)) || !(mask & neighbors[b])) continue;
                int i = pop(mask), last = mask;
                while (last) {
                    int a = take(last), idx = index(mask,a);
                    if (forward[idx] == 0) continue;
                    double *from = marked.data()+idx*n;
                    if (neighbors[b] & (1<<a)) from[i-1] = forward[idx];
                    for (int e=offsets[idx]; e<offsets[idx+1]; ++e) {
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
    std::vector<PathLaw> laws;
    laws.reserve(h_count);
    double top = impossible;
    for (int h=0; h<h_count; ++h) {
        laws.emplace_back(n,node+h*n*n,link+h*(n-1)*n*n);
        top = std::max(top, laws.back().root + prior[h]);
    }
    if (top == impossible) return 0;
    std::vector<double> weights(h_count);
    double norm = 0;
    for (int h=0; h<h_count; ++h) norm += weights[h] = std::exp(laws[h].root+prior[h]-top);

    std::vector<Candidate> candidates;
    Random random;
    for (int h=0; h<h_count; ++h) {
        auto &law = laws[h];
        double w = weights[h]/norm;
        if (!law.paths || w == 0) continue;
        if (law.paths <= 12000) {
            Assignment atoms{};
            auto visit = [&](const Assignment &a, double p) {
                for (int i=0; i<n; ++i) {
                    mass[(h*n+i)*n+a[i]] += p;
                    int adjacent = neighbors[a[i]];
                    for (int j=0; j<i; ++j)
                        if (adjacent & (1<<a[j])) bonds[i*n+j] += p;
                }
                if (law.paths <= capacity || candidates.size() < size_t(capacity*3))
                    candidates.push_back({h,a});
            };
            law.enumerate(0,0,w,atoms,visit);
        } else {
            law.marginals(w,neighbors,mass+h*n*n,bonds);
        }
    }
    for (int i=0; i<n; ++i)
        for (int j=0; j<i; ++j) bonds[j*n+i] = bonds[i*n+j];

    if (candidates.size() > size_t(capacity/2)) candidates.clear();
    auto add = [&](int h, const Assignment &atoms) {
        for (const auto &c : candidates)
            if (c.h == h && c.atoms == atoms) return;
        if (candidates.size() < size_t(capacity)) candidates.push_back({h,atoms});
    };
    for (int h=0; h<h_count; ++h) {
        const auto &law = laws[h];
        if (!law.paths) continue;
        if (law.paths <= 16) {
            Assignment atoms{};
            auto visit = [&](const Assignment &a, double) { add(h,a); };
            law.enumerate(0,0,1,atoms,visit);
        } else {
            int draws = std::min(1200, 24 + int(2.8*capacity*weights[h]/norm));
            for (int j=0; j<draws && candidates.size()<size_t(capacity); ++j)
                add(h,law.draw((j+random.uniform())/draws));
        }
    }
    for (int i=0; i<int(candidates.size()); ++i) {
        output[i*(n+1)] = candidates[i].h;
        std::copy_n(candidates[i].atoms.begin(),n,output+i*(n+1)+1);
    }
    return candidates.size();
}
EOF
python3 - <<'PY'
p='core/models/ensemble.cpp'
s=open(p).read().replace('paths + count[index(1<<a,a)]','paths + std::max(0,count[index(1<<a,a)])')
s=s.replace('    Random random;\n    for (int h=0;', '''    Random random;
    int total_paths = 0;
    double allocation = 0;
    for (int h=0; h<h_count; ++h) {
        total_paths += laws[h].paths;
        allocation += std::sqrt(weights[h]/norm);
    }
    for (int h=0;''',1)
s=s.replace('if (law.paths <= capacity || candidates.size() < size_t(capacity*3))','if (total_paths <= capacity)')
s=s.replace('    if (candidates.size() > size_t(capacity/2)) candidates.clear();\n','')
s=s.replace('    for (int h=0; h<h_count; ++h) {\n        const auto &law', '    for (int h=0; total_paths > capacity && h<h_count; ++h) {\n        const auto &law')
s=s.replace('int draws = std::min(1200, 24 + int(2.8*capacity*weights[h]/norm));\n            for (int j=0; j<draws && candidates.size()<size_t(capacity); ++j)', '''int quota = std::max(1, int((capacity-16*h_count)*std::sqrt(weights[h]/norm)/allocation));
            int draws = std::min(1400, 24 + 4*quota);
            size_t limit = candidates.size()+quota;
            for (int j=0; j<draws && candidates.size()<limit; ++j)''')
# Avoid selecting only the low-CDF tail when essentially all draws are distinct.
s=s.replace('for (int j=0; j<draws && candidates.size()<limit; ++j)\n                add(h,law.draw((j+random.uniform())/draws));','''for (int stride=1; stride<=4 && candidates.size()<limit; ++stride)
                for (int j=stride-1; j<draws && candidates.size()<limit; j+=4)
                    add(h,law.draw((j+random.uniform())/draws));''')
open(p,'w').write(s)
PY
cat >> core/models/ensemble.cpp <<'EOF'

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
        if (m <= 11) {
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
                         double bond_weight,const double *cost,const double *unary,int *output) {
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
    problem.search();
    std::copy(problem.best.begin(),problem.best.end(),output);
}
EOF
cat > core/models/ensemble.py <<'EOF'
# SPDX-License-Identifier: GPL-3.0-only
"""Conditional inference and finite ensemble compression."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import digamma, gammaln


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    # Build in a private temporary directory so separate workers can import concurrently.
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "ensemble.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-march=native", "-shared", "-fPIC",
             str(source), "-o", str(library)],
            check=True,
        )
        dll = ctypes.CDLL(str(library))
    integer = ctypes.c_int
    real = ctypes.c_double
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    dll.infer.argtypes = [integer, integer, doubles, doubles, doubles, integers,
                          doubles, doubles, integer, integers]
    dll.infer.restype = integer
    dll.compress.argtypes = [integer, integer, integer, integer, integers, integers,
                             integers, doubles, real, doubles, doubles, integers]
    dll.compress.restype = None
    return dll


def _rate(x, pocket):
    dist = cdist(x.reshape(-1, 3), pocket).reshape(*x.shape[:-1], len(pocket))
    return np.exp(-0.5 * (dist - 3.5)**2)


def _first_contact(rate, dwell):
    total = rate.sum(axis=-1)
    exposure = total * dwell[None, :, None]
    cumulative = np.cumsum(exposure, axis=1)
    survival = np.exp(-np.concatenate(
        (np.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), axis=1
    ))
    event = survival * -np.expm1(-exposure)
    factor = np.divide(event, total, out=np.zeros_like(event), where=total > 0)
    return rate * factor[..., None], np.exp(-cumulative[:, -1])


def infer(case):
    n = len(case["obs"])
    x = np.concatenate((case["history"][:, :, :n], case["xyz"][:, None, :n]), axis=1)
    h = len(x)
    kinds = case["kinds"][:n]
    graph = case["graph"][:n, :n]
    rate = _rate(x, case["pocket"])
    first, remaining = _first_contact(rate, case["dwell"])
    codes = np.concatenate((first.sum(axis=-1), remaining[:, None]), axis=1)

    v = 0.009 ** float(case["time"])
    expected = ((1 - v) / case["scale"]) * x[:, -1]
    delta = case["obs"][None, :, None, :] - expected[:, None, :, :]
    node = -np.sum(delta**2, axis=-1) / (2*v)
    # The Dirichlet normalizer is common to all possible dominant channels.
    node += (1-v)*np.log(case["simplex"][:, kinds])[None, :, :]
    node += np.log(0.06 + 0.7*codes[:, case["readout"], :])
    # Row constants cancel and keep well-determined log probabilities near zero.
    node -= node.max(axis=(0, 2), keepdims=True)

    distances = np.empty((h, 4, n, n))
    for trajectory in range(h):
        for epoch in range(4):
            positions = x[trajectory, epoch]
            distances[trajectory, epoch] = cdist(positions, positions)
    diagonal = np.arange(n)
    distances[:, :, diagonal, diagonal] = 1
    minimum = distances.min(axis=1)
    effective = minimum * np.sum(
        case["dwell"][None, :, None, None] *
        (minimum[:, None] / distances)**6, axis=1
    )**(-1/6)
    residual = (case["restraint"][None, :, None, None] - effective[:, None])
    residual /= case["sd"][None, :, None, None]
    with np.errstate(over="ignore"):
        link = np.where(np.abs(residual) <= 2.5, -0.5*residual**2, -np.inf)
    link[:, :, diagonal, diagonal] = -np.inf

    neighbors = np.asarray(graph @ (1 << np.arange(n)), dtype=np.int32)
    mass = np.zeros((h,n,n))
    bonds = np.zeros((n,n))
    candidates = np.empty((256, n+1), dtype=np.int32)
    count = _library().infer(
        h, n, np.ascontiguousarray(node), np.ascontiguousarray(link),
        np.log(case["prior"]), neighbors, mass, bonds, len(candidates), candidates
    )
    if count == 0:
        raise ValueError("No jointly supported trajectory and assignment")
    return mass, bonds, candidates[:count], first


def _distance_term(features, occupations, ceiling, types=None):
    distance = cdist(features, features, metric="sqeuclidean")
    if types is not None:
        norms = np.sum(features**2, axis=1)
        distance = np.where(types[:, None] == types, distance, norms[:, None] + norms)
    # For squared Euclidean distances, half the expected distance between two
    # independent draws is the posterior variance. This also avoids subtracting
    # large squared coordinate means when a case has little uncertainty.
    expected = np.einsum("ij,jk->ik", occupations, distance)
    variance = 0.5 * np.sum(occupations*expected)
    weight = 1 / (ceiling*max(1e-8, variance))
    return distance*weight, (expected*weight), variance*weight


def select(case, contacts, mass, bonds, candidates, first):
    h, n, _ = mass.shape
    if len(candidates) == 1:
        result = np.repeat(candidates, 8, axis=0)
        return result[:, 0].copy(), result[:, 1:].copy()

    poses = candidates[:, 0]
    labels = candidates[:, 1:]
    atoms = np.ascontiguousarray(poses[:, None]*n+labels)
    graph = case["graph"][:n, :n]
    kinds, local_kind = np.unique(case["kinds"][:n], return_inverse=True)
    local_kind = local_kind.astype(np.int32)
    row_types = np.ascontiguousarray(local_kind[labels])
    occupations = mass.transpose(1,0,2).reshape(n,h*n)
    types = np.tile(local_kind,h)
    distance = np.zeros((h*n,h*n))
    unary = np.zeros(len(candidates))
    rows = np.arange(n)
    for values, ceiling, resolve_types in (
        (case["xyz"][:, :n], 0.01005, False),
        (contacts[:, :n], 0.01432, False),
        (first.transpose(0,2,1,3), 0.01940, True),
    ):
        delta, expected, variance = _distance_term(
            values.reshape(h*n,-1), occupations, ceiling, types if resolve_types else None
        )
        distance += delta
        unary += expected[rows,atoms].sum(axis=1)-variance

    candidate_graph = graph[labels[:, :, None], labels[:, None, :]]
    graph_masks = np.ascontiguousarray(candidate_graph @ (1 << rows), dtype=np.int32)
    bond_variance = np.sum(bonds*(1-bonds))
    bond_weight = 1/(0.03435*max(1e-8, bond_variance))
    unary += bond_weight*np.sum((candidate_graph-bonds)**2, axis=(1,2))

    # The Dirichlet total concentration is fixed, so KL is a sum of
    # independent channel costs indexed by each channel's particle count.
    probabilities = np.zeros((n,len(kinds)))
    for k in range(len(kinds)):
        probabilities[:, k] = occupations[:, types == k].sum(axis=1)
    probabilities = np.clip(probabilities, 0, 1)
    base = 0.36/13
    target = base + 0.64*probabilities[..., None]
    shape = base + 0.64*np.arange(9)/8
    table = gammaln(target)-gammaln(shape)+(shape-target)*digamma(shape)
    denominator = np.sum(probabilities*table[...,8]+(1-probabilities)*table[...,0])
    cost = np.ascontiguousarray(table * (64/(0.05380*max(1e-8,denominator))))

    # A common unary offset has no effect on fixed-size ensemble selection.
    unary -= unary.min()
    chosen = np.empty(8, dtype=np.int32)
    _library().compress(
        len(candidates), n, len(kinds), h*n, atoms, row_types, graph_masks,
        distance, bond_weight, cost, unary, chosen
    )
    return poses[chosen], labels[chosen]
EOF
python3 - <<'PY'
p='core/models/model.py'
s=open(p).read()
s=s.replace('        raise NotImplementedError("conditional joint mass and bond map")','''        from .ensemble import infer

        mass, bonds, candidates, first = infer(case)
        self._ensemble = (candidates, first)
        return mass, bonds''')
s=s.replace('        raise NotImplementedError("eight admissible trajectories")','''        from .ensemble import select

        candidates, first = self._ensemble
        return select(case, contacts, mass, bonds, candidates, first)''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.cpp'
s=open(p).read().replace('#include <array>','#include <array>\n#include <atomic>').replace('#include <limits>','#include <limits>\n#include <memory>').replace('#include <numeric>','#include <thread>')
at='using Assignment = std::array<int, max_atoms>;'
s=s.replace(at,'''template<class Function>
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

'''+at)
s=s.replace('        std::vector<double> marked((full+1)*n*n);','''        if (std::none_of(neighbors, neighbors+n, [](int mask) { return mask != 0; })) return;
        std::vector<double> marked((full+1)*n*n);
        // The total posterior flow through skipped states is bounded by 1e-9
        // per trajectory, even if a path visits more than one skipped state.
        const double cutoff = weight*1e-9 / ((full+1)*n);''')
s=s.replace('if (forward[idx] == 0) continue;', 'if (forward[idx] <= cutoff) continue;')
start=s.index('    std::vector<PathLaw> laws;')
end=s.index('    auto add =',start)
s=s[:start]+'''    std::vector<std::unique_ptr<PathLaw>> laws(h_count);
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

'''+s[end:]
s=s.replace('const auto &law = laws[h];','const auto &law = *laws[h];')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.py'
s=open(p).read().replace('"-shared", "-fPIC",','"-shared", "-fPIC", "-pthread",')
s=s.replace('''    minimum = distances.min(axis=1)
    effective = minimum * np.sum(
        case["dwell"][None, :, None, None] *
        (minimum[:, None] / distances)**6, axis=1
    )**(-1/6)
    residual = (case["restraint"][None, :, None, None] - effective[:, None])
    residual /= case["sd"][None, :, None, None]
    with np.errstate(over="ignore"):
        link = np.where(np.abs(residual) <= 2.5, -0.5*residual**2, -np.inf)
''','''    dwell = case["dwell"][None, :, None, None]
    with np.errstate(over="ignore", divide="ignore"):
        effective = np.sum(dwell * distances**(-6), axis=1)**(-1/6)
        if np.any(effective == 0):
            minimum = distances.min(axis=1)
            scaled = minimum * np.sum(dwell * (minimum[:, None] / distances)**6,
                                      axis=1)**(-1/6)
            effective = np.where(effective == 0, scaled, effective)
        residual = (case["restraint"][None, :, None, None] - effective[:, None])
        residual /= case["sd"][None, :, None, None]
        link = np.where(np.abs(residual) <= 2.5, -0.5*residual**2, -np.inf)
''')
open(p,'w').write(s)
p='core/models/model.py'
s=open(p).read().replace('self._ensemble = (candidates, first)','self._ensemble = (case, mass, candidates, first)')
s=s.replace('''        from .ensemble import select

        candidates, first = self._ensemble
''','''        from .ensemble import infer, select

        pending = getattr(self, "_ensemble", None)
        if pending is not None and pending[0] is case and pending[1] is mass:
            _, _, candidates, first = pending
            del self._ensemble
        else:
            _, _, candidates, first = infer(case)
''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.py'
s=open(p).read().replace('np.empty((256, n+1)', 'np.empty((384, n+1)')
s=s.replace('    cost = np.ascontiguousarray(table * (64/(0.05380*max(1e-8,denominator))))','''    fixed_rows = np.all(row_types == row_types[0], axis=0)
    table[fixed_rows] = 0
    cost = np.ascontiguousarray(table * (64/(0.05380*max(1e-8,denominator))))''')
open(p,'w').write(s)
p='core/models/ensemble.cpp'
s=open(p).read().replace('if (m <= 11)', 'if (m <= 12)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.cpp'
s=open(p).read()
s=s.replace('''    int n, full;
''','''    int n, full, states;
''')
s=s.replace('''        : n(size), full((1 << n) - 1), node(nodes), link(links),
          allowed(n*n), suffix((full+1)*n, impossible), forward((full+1)*n),
          count((full+1)*n)''','''        : n(size), full((1 << n) - 1), states((1 << (n-1))*n),
          node(nodes), link(links), allowed(n*n), suffix(states, impossible),
          forward(states), count(states)''')
s=s.replace('    int index(int mask, int a) const { return mask*n+a; }','''    int index(int mask, int a) const {
        // Atom a is always present in its state's mask.
        int lower = (1 << a)-1;
        return ((mask & lower) | ((mask >> 1) & ~lower))*n+a;
    }''')
s=s.replace('''        std::vector<int> offsets((full+1)*n+1);''','''        std::vector<int> offsets(states);
        std::vector<uint8_t> lengths(states);''')
s=s.replace('''            for (int a=0; a<n; ++a) {
                int idx = index(mask,a);
                offsets[idx] = edges.size();''','''            int last = mask;
            while (last) {
                int a = take(last), idx = index(mask,a);
                offsets[idx] = edges.size();''')
s=s.replace('''                    edges.push_back({next,p});
                    forward[next] += f*p;''','''                    edges.push_back({next,p});
                    ++lengths[idx];
                    forward[next] += f*p;''')
s=s.replace('        offsets.back() = edges.size();\n','')
s=s.replace('std::vector<double> marked((full+1)*n*n);','std::vector<double> marked(states*n);').replace('weight*1e-9 / ((full+1)*n)','weight*1e-9 / states').replace('e<offsets[idx+1]','e<offsets[idx]+lengths[idx]')
open(p,'w').write(s)
p='core/models/ensemble.py'
s=open(p).read()
s=s.replace('    neighbors = np.asarray(graph @ (1 << np.arange(n)), dtype=np.int32)','''    complement = np.count_nonzero(graph) > n*(n-1)/2
    if complement:
        graph = 1 - graph - np.eye(n, dtype=graph.dtype)
    neighbors = np.asarray(graph @ (1 << np.arange(n)), dtype=np.int32)''')
s=s.replace('    return mass, bonds, candidates[:count], first','''    if complement:
        bonds = 1 - bonds
        np.fill_diagonal(bonds, 0)
    return mass, bonds, candidates[:count], first''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.cpp'
s=open(p).read().replace('double bond_weight,const double *cost,const double *unary,int *output) {','''double bond_weight,const double *cost,const double *unary,
                         const int *incumbent,int *output) {''')
s=s.replace('''    problem.search();
''','''    if (incumbent[0] >= 0) {
        std::copy_n(incumbent,particles,problem.selected.begin());
        for (int c : problem.selected) problem.change(c,1);
        problem.record();
        std::fill(problem.counts.begin(),problem.counts.end(),0);
    }
    problem.search();
''')
open(p,'w').write(s)
p='core/models/ensemble.py'
s=open(p).read()
s=s.replace('integers, doubles, real, doubles, doubles, integers]', 'integers, doubles, real, doubles, doubles, integers, integers]')
s=s.replace('return mass, bonds, candidates[:count], first','return mass, bonds, candidates[:count], first, np.isfinite(link)')
s=s[:s.index('def select(')]+'''def _neighbors(ensemble, support):
    """Try changes to a complete assignment and check all link restraints."""
    n = ensemble.shape[1]-1
    rows = np.arange(n)
    moves = []
    for i in range(n):
        for j in range(i+1, n):
            swap = rows.copy()
            swap[[i,j]] = swap[[j,i]]
            moves.append(swap)
            if j-i >= 3:
                reverse = rows.copy()
                reverse[i:j+1] = reverse[i:j+1][::-1]
                moves.append(reverse)
    proposals = []
    for row in np.unique(ensemble, axis=0):
        transitions = np.column_stack((np.full(len(moves), row[0]), row[1:][moves]))
        trajectories = np.column_stack((np.arange(len(support)),
                                        np.broadcast_to(row[1:], (len(support), n))))
        proposals.extend((transitions, trajectories))
    proposals = np.unique(np.concatenate(proposals), axis=0)
    valid = support[proposals[:, :1], rows[:-1], proposals[:, 1:-1],
                    proposals[:, 2:]].all(axis=1)
    return proposals[valid].astype(np.int32, copy=False)


def select(case, contacts, mass, bonds, candidates, first, support):
    h, n, _ = mass.shape
    if len(candidates) == 1:
        result = np.repeat(candidates, 8, axis=0)
        return result[:, 0].copy(), result[:, 1:].copy()

    graph = case["graph"][:n, :n]
    kinds, local_kind = np.unique(case["kinds"][:n], return_inverse=True)
    local_kind = local_kind.astype(np.int32)
    occupations = mass.transpose(1,0,2).reshape(n,h*n)
    types = np.tile(local_kind,h)
    distance = np.zeros((h*n,h*n))
    expected_distance = np.zeros((n,h*n))
    rows = np.arange(n)
    for values, ceiling, resolve_types in (
        (case["xyz"][:, :n], 0.01005, False),
        (contacts[:, :n], 0.01432, False),
        (first.transpose(0,2,1,3), 0.01940, True),
    ):
        delta, expected = _distance_term(
            values.reshape(h*n,-1), occupations, ceiling, types if resolve_types else None
        )
        distance += delta
        expected_distance += expected

    bond_variance = np.sum(bonds*(1-bonds))
    bond_weight = 1/(0.03435*max(1e-8, bond_variance))

    # The Dirichlet total concentration is fixed, so KL is a sum of
    # independent channel costs indexed by each channel's particle count.
    probabilities = np.zeros((n,len(kinds)))
    for k in range(len(kinds)):
        probabilities[:, k] = occupations[:, types == k].sum(axis=1)
    probabilities = np.clip(probabilities, 0, 1)
    base = 0.36/13
    target = base + 0.64*probabilities[..., None]
    shape = base + 0.64*np.arange(9)/8
    table = gammaln(target)-gammaln(shape)+(shape-target)*digamma(shape)
    denominator = np.sum(probabilities*table[...,8]+(1-probabilities)*table[...,0])
    table *= 64/(0.05380*max(1e-8,denominator))

    def terms(options):
        labels = options[:, 1:]
        atoms = np.ascontiguousarray(options[:, :1]*n+labels)
        row_types = np.ascontiguousarray(local_kind[labels])
        adjacency = graph[labels[:, :, None], labels[:, None, :]]
        unary = expected_distance[rows,atoms].sum(axis=1)
        unary += bond_weight*np.sum((adjacency-bonds)**2, axis=(1,2))
        return atoms, row_types, adjacency, unary

    def optimize(options, inputs, incumbent):
        atoms, row_types, adjacency, unary = inputs
        graph_masks = np.ascontiguousarray(adjacency @ (1 << rows), dtype=np.int32)
        cost = table.copy()
        cost[np.all(row_types == row_types[0], axis=0)] = 0
        chosen = np.empty(8, dtype=np.int32)
        _library().compress(
            len(options), n, len(kinds), h*n, atoms, row_types, graph_masks,
            distance, bond_weight, cost, unary-unary.min(), incumbent, chosen
        )
        return options[chosen]

    ensemble = optimize(candidates, terms(candidates), np.full(8,-1,dtype=np.int32))
    if len(candidates) > 12:
        proposals = _neighbors(ensemble, support)
        options, inverse = np.unique(
            np.concatenate((candidates, proposals, ensemble)), axis=0, return_inverse=True
        )
        if len(options) > len(candidates):
            incumbent = inverse[-8:]
            atoms, row_types, adjacency, unary = inputs = terms(options)
            # Rank new paths by their cost as a replacement for each particle.
            # Keep alternatives from all eight slots for a second joint search.
            pair = distance[atoms[:, None, :],atoms[incumbent]].sum(axis=2)
            pair += bond_weight*np.count_nonzero(
                adjacency[:, None] != adjacency[incumbent], axis=(2,3)
            )
            selected_types = row_types[incumbent]
            counts = (selected_types[..., None] == np.arange(len(kinds))).sum(axis=0)
            partial = counts[rows,row_types]
            costs = np.empty((8, len(options)))
            for slot in range(8):
                remaining = partial - (row_types == selected_types[slot])
                incremental = table[rows,row_types,remaining+1]-table[rows,row_types,remaining]
                costs[slot] = 8*unary-pair.sum(axis=1)+pair[:,slot]+incremental.sum(axis=1)
            top = np.argsort(costs, axis=1, kind="stable")[:, :12]
            keep = np.unique(np.concatenate((incumbent, top.ravel())))
            ensemble = optimize(options[keep], tuple(array[keep] for array in inputs),
                                np.searchsorted(keep,incumbent).astype(np.int32))
    return ensemble[:, 0].copy(), ensemble[:, 1:].copy()
'''
s=s.replace('def _distance_term(features, occupations, ceiling, types=None):','def _distance_term(features, occupations, ceiling, types=None):').replace('return distance*weight, (expected*weight), variance*weight','return distance*weight, expected*weight')
open(p,'w').write(s)
p='core/models/model.py'
s=open(p).read().replace('mass, bonds, candidates, first = infer(case)','mass, bonds, candidates, first, support = infer(case)').replace('(case, mass, candidates, first)','(case, mass, candidates, first, support)').replace('_, _, candidates, first =','_, _, candidates, first, support =').replace('bonds, candidates, first)','bonds, candidates, first, support)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='core/models/ensemble.py'
s=open(p).read()
s=s.replace('''    diagonal = np.arange(n)
    distances[:, :, diagonal, diagonal] = 1
''','''    diagonal = np.arange(n)
    distances[:, :, diagonal, diagonal] = 1
    zero_h, zero_e, zero_a, zero_b = np.nonzero(distances == 0)
    if len(zero_a):
        # Recover distances whose squares underflowed in the Euclidean kernel.
        diff = x[zero_h,zero_e,zero_a] - x[zero_h,zero_e,zero_b]
        distances[zero_h,zero_e,zero_a,zero_b] = np.hypot(
            np.hypot(diff[:,0], diff[:,1]), diff[:,2]
        )
''')
open(p,'w').write(s)
PY
