// Build with g++ -O3 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -fPIC -shared
// -I/usr/include/eigen3 planner.cpp -o _planner.so
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int capacity = 32;
constexpr double ridge = 2e-9;
using Mask = uint64_t;
using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, capacity, 1>;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, capacity, capacity>;

Mask bit(int i) { return Mask{1} << i; }
int count(Mask mask) { return __builtin_popcountll(mask); }

struct Fit {
    Vector weights;
    Mask active = 0;
    double cost = 0;
};

struct Vertex {
    Matrix gram;
    Mask support;
    Fit fit;
    std::array<double, capacity> del;
    std::array<double, capacity> add;

    // Solve the nonnegative least-squares problem from its Gram matrix.
    // The unit-sum residual contributes an all-ones Gram term and target.
    Fit solve(Mask allowed, const Fit& start) const {
        const int n = gram.rows();
        Fit result{start.weights, start.active & allowed, 0};
        for (int i = 0; i < n; ++i) {
            if (!(result.active & bit(i))) result.weights[i] = 0;
        }
        Matrix system;
        std::array<int, capacity> indices;
        for (int iteration = 0; iteration < 4 * n; ++iteration) {
            if (result.active) {
                int size = 0;
                for (Mask remaining = result.active; remaining; remaining &= remaining - 1) {
                    indices[size++] = __builtin_ctzll(remaining);
                }
                system.resize(size, size);
                for (int j = 0; j < size; ++j) {
                    for (int i = j; i < size; ++i) {
                        system(i, j) = gram(indices[i], indices[j]);
                    }
                }
                Vector candidate = system.llt().solve(Vector::Ones(size));
                int leaving = -1;
                double step = 1;
                for (int i = 0; i < size; ++i) {
                    const double old = result.weights[indices[i]];
                    if (candidate[i] < 0 && old / (old - candidate[i]) < step) {
                        step = old / (old - candidate[i]);
                        leaving = indices[i];
                    }
                }
                for (int i = 0; i < size; ++i) {
                    double& weight = result.weights[indices[i]];
                    weight = std::max(0.0, weight + step * (candidate[i] - weight));
                }
                if (leaving >= 0) {
                    result.active &= ~bit(leaving);
                    result.weights[leaving] = 0;
                    continue;
                }
            }
            const Vector gradient = gram * result.weights;
            int entering = -1;
            double lowest = 1 - 2e-11;
            for (Mask remaining = allowed & ~result.active; remaining; remaining &= remaining - 1) {
                const int i = __builtin_ctzll(remaining);
                if (gradient[i] < lowest) {
                    lowest = gradient[i];
                    entering = i;
                }
            }
            if (entering < 0) break;
            result.active |= bit(entering);
        }
        const double sum = result.weights.sum();
        result.cost = std::max(0.0, result.weights.dot(gram * result.weights) - 2 * sum + 1);
        return result;
    }

    void refresh(bool additions) {
        for (int i = 0; i < gram.rows(); ++i) {
            if (support & bit(i)) {
                del[i] = (fit.active & bit(i)) ? solve(support ^ bit(i), fit).cost - fit.cost : 0;
            } else if (additions) {
                add[i] = solve(support | bit(i), fit).cost - fit.cost;
            }
        }
    }

    void change(Mask next, bool additions) {
        fit = solve(next, fit);
        support = next;
        refresh(additions);
    }
};

struct Edge { int row, col; };
struct Move {
    Edge remove{}, insert{};
    double delta = -1e-11;
};

struct Graph {
    int n, minimum;
    std::vector<Vertex> vertices;
    Vertex& row(int i) { return vertices[i]; }
    Vertex& col(int j) { return vertices[n + j]; }

    // Removing a shared edge changes the fit costs at both endpoints.
    // Refit and refresh the affected vertices after each deletion.
    void prune(int remaining) {
        while (remaining--) {
            Edge remove{};
            double best = std::numeric_limits<double>::infinity();
            for (int i = 0; i < n; ++i) {
                if (count(row(i).support) <= minimum) continue;
                for (Mask edges = row(i).support; edges; edges &= edges - 1) {
                    const int j = __builtin_ctzll(edges);
                    if (count(col(j).support) <= minimum) continue;
                    const double cost = row(i).del[j] + col(j).del[i];
                    if (cost < best) {
                        best = cost;
                        remove = {i, j};
                    }
                }
            }
            if (!std::isfinite(best)) break;
            row(remove.row).change(row(remove.row).support ^ bit(remove.col), false);
            col(remove.col).change(col(remove.col).support ^ bit(remove.row), false);
        }
    }

    void refine(int iterations) {
        for (Vertex& vertex : vertices) vertex.refresh(true);
        std::vector<Edge> present, absent;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            present.clear();
            absent.clear();
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    ((row(i).support & bit(j)) ? present : absent).push_back({i, j});
                }
            }
            auto add_cost = [&](Edge e) { return row(e.row).add[e.col] + col(e.col).add[e.row]; };
            std::stable_sort(absent.begin(), absent.end(),
                [&](Edge a, Edge b) { return add_cost(a) < add_cost(b); });
            Move best;
            for (const Edge remove : present) {
                Vertex& r = row(remove.row);
                Vertex& c = col(remove.col);
                const bool row_can_lose = count(r.support) > minimum;
                const bool col_can_lose = count(c.support) > minimum;
                if (!row_can_lose || !col_can_lose) continue;
                for (Edge insert : absent) {
                    if (insert.row == remove.row || insert.col == remove.col) continue;
                    const double delta = r.del[remove.col] + c.del[remove.row] + add_cost(insert);
                    if (delta < best.delta) best = {remove, insert, delta};
                    break;
                }
            }
            // A swap at a common endpoint can be much cheaper than either deletion alone.
            for (Edge insert : absent) {
                if (best.delta < -1e-11 && add_cost(insert) >= best.delta) break;
                Vertex& r = row(insert.row);
                Vertex& c = col(insert.col);
                for (Mask edges = r.support; edges; edges &= edges - 1) {
                    const int j = __builtin_ctzll(edges);
                    if (count(col(j).support) <= minimum) continue;
                    const double lower = add_cost(insert) + col(j).del[insert.row];
                    if (lower >= best.delta) continue;
                    const double delta = r.solve((r.support | bit(insert.col)) ^ bit(j), r.fit).cost
                        - r.fit.cost + c.add[insert.row] + col(j).del[insert.row];
                    if (delta < best.delta) best = {{insert.row, j}, insert, delta};
                }
                for (Mask edges = c.support; edges; edges &= edges - 1) {
                    const int i = __builtin_ctzll(edges);
                    if (count(row(i).support) <= minimum) continue;
                    const double lower = add_cost(insert) + row(i).del[insert.col];
                    if (lower >= best.delta) continue;
                    const double delta = c.solve((c.support | bit(insert.row)) ^ bit(i), c.fit).cost
                        - c.fit.cost + r.add[insert.col] + row(i).del[insert.col];
                    if (delta < best.delta) best = {{i, insert.col}, insert, delta};
                }
            }
            if (best.delta >= -1e-11) break;
            const Edge a = best.remove, b = best.insert;
            if (a.row == b.row) {
                row(a.row).change(row(a.row).support ^ bit(a.col) ^ bit(b.col), true);
            } else {
                row(a.row).change(row(a.row).support ^ bit(a.col), true);
                row(b.row).change(row(b.row).support ^ bit(b.col), true);
            }
            if (a.col == b.col) {
                col(a.col).change(col(a.col).support ^ bit(a.row) ^ bit(b.row), true);
            } else {
                col(a.col).change(col(a.col).support ^ bit(a.row), true);
                col(b.col).change(col(b.col).support ^ bit(b.row), true);
            }
        }
    }
};
}

extern "C" void plan_graph(int n, int degree, int minimum, const double* grams,
                           const double* initial, double* out) {
    Graph graph{n, minimum, std::vector<Vertex>(2 * n)};
    for (int k = 0; k < 2 * n; ++k) {
        Vertex& vertex = graph.vertices[k];
        vertex.gram = Eigen::Map<const Matrix>(grams + k * n * n, n, n);
        vertex.gram.diagonal().array() += ridge;
        vertex.support = bit(n) - 1;
        vertex.fit = {Vector::Constant(n, 1.0 / n), vertex.support, 0};
        if (initial) {
            vertex.support = 0;
            for (int i = 0; i < n; ++i) {
                const double weight = initial[k * n + i];
                vertex.fit.weights[i] = weight;
                if (weight > 0) vertex.support |= bit(i);
            }
            vertex.fit.active = vertex.support;
        }
        vertex.fit = vertex.solve(vertex.support, vertex.fit);
        if (!initial) vertex.refresh(false);
    }
    if (!initial) graph.prune(n * (n - degree));
    graph.refine(initial ? 48 : 80);
    for (int k = 0; k < 2 * n; ++k) {
        const Vertex& vertex = graph.vertices[k];
        const double sum = vertex.fit.weights.sum();
        for (int i = 0; i < n; ++i) {
            out[k * n + i] = vertex.support & bit(i)
                ? 1e-7 + (1 - 1e-7 * count(vertex.support)) * vertex.fit.weights[i] / sum : 0;
        }
    }
}
