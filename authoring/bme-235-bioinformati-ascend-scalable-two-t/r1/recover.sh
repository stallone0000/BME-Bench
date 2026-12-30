set -eu
cat > network.cpp <<'EOF'
// GPL-3. Sparse Gaussian regressions with shared slopes and cohort variances.
#include <R.h>
#include <Rinternals.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int max_columns = 62;
constexpr int max_parents = 5;
constexpr int max_cohorts = 5;
using Gram = std::array<double, max_columns * max_columns>;
using Parents = std::array<int, max_parents>;
using Slopes = std::array<double, max_parents>;

struct Fit {
    double score = std::numeric_limits<double>::infinity();
    Slopes slopes{};
};

struct Data {
    int p, d, q, cohorts;
    const double* cross;
    const int* df;
    Gram pooled{};
    std::array<double, max_columns> scale{};
    std::array<Gram, max_cohorts> grams{};

    Data(int p, int d, const double* cross, const int* df, int cohorts)
        : p(p), d(d), q(p+d), cohorts(cohorts), cross(cross), df(df) {
        for (int i = 0; i < q; ++i) {
            double sum = 0;
            for (int c = 0; c < cohorts; ++c)
                sum += cross[c*q*q + i*q + i];
            scale[i] = std::sqrt(std::max(sum, 1e-100));
        }
        for (int c = 0; c < cohorts; ++c)
            for (int i = 0; i < q; ++i)
                for (int j = 0; j < q; ++j) {
                    int cell = i*q+j;
                    grams[c][cell] = cross[c*q*q+cell]/(scale[i]*scale[j]);
                    pooled[cell] += grams[c][cell];
                }
    }

    // Optimize the profile likelihood by alternating shared weighted least
    // squares with the closed-form variance update for each cohort.
    Fit fit(int target, const Parents& parents, int k, int iterations) const {
        double blocks[max_cohorts][max_parents+1][max_parents+1];
        int variables[max_parents+1];
        std::copy_n(parents.begin(), k, variables);
        variables[k] = target;
        for (int c = 0; c < cohorts; ++c)
            for (int i = 0; i <= k; ++i)
                for (int j = 0; j <= i; ++j)
                    blocks[c][i][j] = grams[c][variables[i]*q+variables[j]];

        double weight[max_cohorts];
        std::fill_n(weight, cohorts, 1.0);
        Fit best;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            double L[max_parents+1][max_parents+1];
            for (int i = 0; i <= k; ++i) {
                int last = std::min(i, k-1);
                for (int j = 0; j <= last; ++j) {
                    double a = 0;
                    for (int c = 0; c < cohorts; ++c)
                        a += weight[c] * blocks[c][i][j];
                    for (int h = 0; h < j; ++h)
                        a -= L[i][h] * L[j][h];
                    L[i][j] = i == j ? std::sqrt(std::max(a, 1e-12))
                                      : a / L[j][j];
                }
            }
            Slopes slopes{};
            for (int i = k-1; i >= 0; --i) {
                double v = L[k][i];
                for (int j = i+1; j < k; ++j)
                    v -= L[j][i] * slopes[j];
                slopes[i] = v / L[i][i];
            }
            double score = 0, weight_sum = 0;
            for (int c = 0; c < cohorts; ++c) {
                double rss = blocks[c][k][k];
                for (int i = 0; i < k; ++i) {
                    double a = blocks[c][i][i] * slopes[i] - 2*blocks[c][k][i];
                    for (int j = 0; j < i; ++j)
                        a += 2*blocks[c][i][j]*slopes[j];
                    rss += slopes[i]*a;
                }
                rss = std::max(rss, 1e-13);
                weight[c] = df[c]/rss;
                weight_sum += weight[c];
                score += df[c]*std::log(rss);
            }
            if (best.score-score < 1e-6) break;
            best = {score, slopes};
            for (int c = 0; c < cohorts; ++c)
                weight[c] *= cohorts/weight_sum;
            if (k == 0) break;
        }
        return best;
    }

    Fit local(int target, Parents& parents, int k, double penalty_z,
              bool final_stage, unsigned upstream_hint) const {
        // Project each upstream column onto the proposed transcript parents.
        // Their residual covariance ranks the one- and two-input models.
        double projection[max_columns][3];
        double variance[max_columns], response[max_columns], single[max_columns];
        for (int i = 0; i < k; ++i) {
            int v = parents[i];
            for (int j = 0; j <= i; ++j) {
                double a = pooled[v*q+parents[j]];
                for (int h = 0; h < j; ++h)
                    a -= projection[v][h]*projection[parents[j]][h];
                projection[v][j] = i == j ? std::sqrt(std::max(a, 1e-12))
                                          : a / projection[parents[j]][j];
            }
        }
        for (int v = 0; v < p; ++v) {
            for (int j = 0; j < k; ++j) {
                double a = pooled[v*q+parents[j]];
                for (int h = 0; h < j; ++h)
                    a -= projection[v][h]*projection[parents[j]][h];
                projection[v][j] = a / projection[parents[j]][j];
            }
        }
        for (int j = 0; j < k; ++j) {
            double a = pooled[target*q+parents[j]];
            for (int h = 0; h < j; ++h)
                a -= projection[target][h]*projection[parents[j]][h];
            projection[target][j] = a / projection[parents[j]][j];
        }
        std::array<int, max_columns> ranked;
        for (int v = 0; v < p; ++v) {
            double var = pooled[v*q+v], cov = pooled[v*q+target];
            for (int h = 0; h < k; ++h) {
                var -= projection[v][h]*projection[v][h];
                cov -= projection[v][h]*projection[target][h];
            }
            variance[v] = std::max(var, 1e-12);
            response[v] = cov;
            single[v] = cov*cov/variance[v];
            ranked[v] = v;
        }
        int anchor_count = std::min(p, final_stage ? 12 : 6);
        std::partial_sort(ranked.begin(), ranked.begin()+anchor_count, ranked.begin()+p,
            [&](int a, int b) { return single[a] == single[b] ? a < b : single[a] > single[b]; });
        const int iterations = final_stage ? 14 : 4;
        Fit best = fit(target, parents, k, iterations);
        auto consider = [&](int a, int b) {
            parents[k] = a;
            if (b >= 0) parents[k+1] = b;
            Fit candidate = fit(target, parents, k+(b >= 0 ? 2 : 1), iterations);
            candidate.score += penalty_z * (b >= 0 ? 2 : 1);
            if (candidate.score < best.score) best = candidate;
        };
        for (int i = 0; i < (final_stage ? 4 : 2); ++i)
            consider(ranked[i], -1);

        struct Pair { double gain; int a, b; };
        std::array<Pair, 5> pairs;
        for (Pair& pair : pairs) pair = {-1, -1, -1};
        int keep = final_stage ? 5 : 2;
        int rank[max_columns];
        std::fill_n(rank, p, p);
        for (int i = 0; i < anchor_count; ++i) rank[ranked[i]] = i;
        for (int i = 0; i < anchor_count; ++i) {
            int a = ranked[i];
            double reverse_var = 1/variance[a];
            for (int b = 0; b < p; ++b) {
                if (rank[b] <= i) continue;
                double cov = pooled[a*q+b];
                for (int h = 0; h < k; ++h)
                    cov -= projection[a][h]*projection[b][h];
                double cov_over_var = cov*reverse_var;
                double var_b = std::max(variance[b]-cov*cov_over_var, 1e-12);
                double residual = response[b]-cov_over_var*response[a];
                double gain = single[a]+residual*residual/var_b;
                if (gain <= pairs[keep-1].gain) continue;
                int position = keep-1;
                while (position > 0 && gain > pairs[position-1].gain) {
                    pairs[position] = pairs[position-1];
                    --position;
                }
                pairs[position] = {gain, a, b};
            }
        }
        for (int i = 0; i < keep && pairs[i].a >= 0; ++i)
            consider(pairs[i].a, pairs[i].b);
        return best;
    }
};

template<class Callback>
void subsets(unsigned mask, Parents& parents, int p, int start, int count,
             unsigned selected, const Callback& callback) {
    callback(parents, count, selected);
    if (count == 3) return;
    for (unsigned rest = mask >> start; rest; rest &= rest-1) {
        int i = start + __builtin_ctz(rest);
        parents[count] = p+i;
        subsets(mask, parents, p, i+1, count+1, selected | (1u<<i), callback);
    }
}
}

extern "C" SEXP network_search(SEXP cross, SEXP df, SEXP p_, SEXP d_, SEXP eligible) {
    int p = Rf_asInteger(p_), d = Rf_asInteger(d_);
    Data data(p, d, REAL(cross), INTEGER(df), Rf_length(df));
    int observations = 0;
    for (int c = 0; c < data.cohorts; ++c) observations += data.df[c];
    double log_n = std::log(observations);
    double penalty_z = log_n + 1.15*std::log(p/3.0);
    double penalty_x = log_n + 0.65*std::log(d/3.0);
    unsigned states = 1u<<d, full = states-1;
    Parents parents{};
    if (eligible != R_NilValue) {
        SEXP result = PROTECT(Rf_allocMatrix(REALSXP, d, d));
        double* coefficients = REAL(result);
        std::fill_n(coefficients, d*d, 0.0);
        for (int j = 0; j < d; ++j) {
            unsigned mask = 0;
            for (int i = 0; i < d; ++i)
                if (LOGICAL(eligible)[i+d*j]) mask |= 1u<<i;
            double best = std::numeric_limits<double>::infinity();
            subsets(mask, parents, p, 0, 0, 0,
                [&](Parents& par, int k, unsigned) {
                    Fit model = data.local(p+j, par, k, penalty_z, true, 0);
                    double score = model.score + penalty_x*k;
                    if (score >= best) return;
                    best = score;
                    std::fill_n(coefficients+d*j, d, 0.0);
                    for (int h = 0; h < k; ++h) {
                        int parent = par[h];
                        double slope = model.slopes[h]*data.scale[p+j]/data.scale[parent];
                        coefficients[d*j+parent-p] = std::max(-3.0, std::min(3.0, slope));
                    }
                });
        }
        UNPROTECT(1);
        return result;
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> scores(d*states, inf);
    for (int j = 0; j < d; ++j) {
        double* row = scores.data()+j*states;
        unsigned possible = full ^ (1u<<j);
        subsets(possible, parents, p, 0, 0, 0,
            [&](Parents& par, int k, unsigned selected) {
                row[selected] = data.local(p+j, par, k, penalty_z, false, 0).score
                                + penalty_x*k;
            });
        // The subset minimum gives the best model with parents in any prefix.
        for (unsigned bit = 1; bit < states; bit <<= 1) {
            if (!(possible & bit)) continue;
            for (unsigned base = 0; base < states; base += 2*bit)
                for (unsigned a = base; a < base+bit; ++a)
                    row[a+bit] = std::min(row[a+bit], row[a]);
        }
    }
    std::vector<double> best(states, inf);
    std::vector<int> last(states);
    best[0] = 0;
    for (unsigned set = 1; set < states; ++set)
        for (unsigned rest = set; rest; rest &= rest-1) {
            int j = __builtin_ctz(rest);
            unsigned prefix = set ^ (1u<<j);
            double score = best[prefix] + scores[j*states+prefix];
            if (score < best[set]-1e-8) {
                best[set] = score;
                last[set] = j;
            }
        }
    SEXP result = PROTECT(Rf_allocVector(INTSXP, d));
    unsigned set = full;
    for (int i = d-1; i >= 0; --i) {
        int j = last[set];
        INTEGER(result)[i] = j+1;
        set ^= 1u<<j;
    }
    UNPROTECT(1);
    return result;
}
EOF
cat > order.R <<'EOF'
# GPL-3. Modified 2026-12-30. Extend the first sweep with cohort data.
network_native <- local({
  source_file <- normalizePath("network.cpp", mustWork = TRUE)
  build_dir <- tempfile("network-build-")
  dir.create(build_dir)
  file.copy(source_file, build_dir)
  old_dir <- setwd(build_dir)
  on.exit(setwd(old_dir))
  status <- system2(file.path(R.home("bin"), "R"),
                    c("CMD", "SHLIB", "network.cpp"),
                    stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(status, "status"))) {
    stop(paste(c("Could not compile network.cpp", status), collapse = "\n"))
  }
  dll <- dyn.load(file.path(build_dir, paste0("network", .Platform$dynlib.ext)))
  getNativeSymbolInfo("network_search", dll)
})

network_fit <- function(panels, d, eligible = NULL) {
  cross <- lapply(panels, function(panel) crossprod(scale(panel, scale = FALSE)))
  df <- vapply(panels, nrow, integer(1)) - 1L
  .Call(network_native, unlist(cross, use.names = FALSE), df,
        ncol(panels[[1L]]) - d, d, eligible)
}

arrange <- function(panels, seed) {
  names(seed)[network_fit(panels, length(seed))]
}
EOF
cat > effects.R <<'EOF'
# GPL-3. Modified 2026-12-30. Complete the signed network after pool refresh.
estimate <- function(panels, seed, ord, pa, allowed) {
  coefficients <- network_fit(panels, ncol(allowed), allowed)
  dimnames(coefficients) <- dimnames(allowed)
  coefficients
}
EOF
python3 - <<'PY'
p='network.cpp'
s=open(p).read().replace('    const double* cross;\n','').replace('cohorts(cohorts), cross(cross), df(df)', 'cohorts(cohorts), df(df)')
s=s.replace('    Slopes slopes{};\n};','    Slopes slopes{};\n    std::array<double, max_cohorts> weights{};\n};',1)
s=s.replace('            best = {score, slopes};\n            for (int c = 0; c < cohorts; ++c)\n                weight[c] *= cohorts/weight_sum;', '''            best.score = score;
            best.slopes = slopes;
            for (int c = 0; c < cohorts; ++c) {
                weight[c] *= cohorts/weight_sum;
                best.weights[c] = weight[c];
            }''')
a=s.index('    Fit local(')
b=s.index('\n};\n\ntemplate',a)
s=s[:a]+'''    Fit local(int target, Parents& parents, int k, double penalty_z,
              bool final_stage) const {
        const int iterations = final_stage ? 18 : 5;
        Fit best = fit(target, parents, k, iterations);
        bool tried_single[max_columns]{};
        bool tried_pair[max_columns][max_columns]{};
        auto consider = [&](int a, int b) {
            bool& tried = b < 0 ? tried_single[a]
                                : tried_pair[std::min(a,b)][std::max(a,b)];
            if (tried) return;
            tried = true;
            parents[k] = a;
            if (b >= 0) parents[k+1] = b;
            Fit candidate = fit(target, parents, k+(b >= 0 ? 2 : 1), iterations);
            candidate.score += penalty_z * (b >= 0 ? 2 : 1);
            if (candidate.score < best.score) best = candidate;
        };

        // Use pooled moments for the initial search, then let cohorts
        // with smaller fitted innovation variances inform a second search.
        for (int pass = 0; pass < 2; ++pass) {
            auto weights = best.weights;
            if (pass > 0) {
                auto limits = std::minmax_element(weights.begin(), weights.begin()+cohorts);
                if (*limits.second < 2.25 * *limits.first) break;
            }
            auto moment = [&](int a, int b) {
                int index = a*q+b;
                if (pass == 0) return pooled[index];
                double value = 0;
                for (int c = 0; c < cohorts; ++c)
                    value += weights[c] * grams[c][index];
                return value;
            };

            // Residualize the upstream columns and the response against
            // the proposed transcript parents once for all input models.
            double projection[max_columns][3];
            for (int i = 0; i < k; ++i) {
                int v = parents[i];
                for (int j = 0; j <= i; ++j) {
                    double a = moment(v, parents[j]);
                    for (int h = 0; h < j; ++h)
                        a -= projection[v][h]*projection[parents[j]][h];
                    projection[v][j] = i == j ? std::sqrt(std::max(a, 1e-12))
                                              : a / projection[parents[j]][j];
                }
            }
            auto project = [&](int v) {
                for (int j = 0; j < k; ++j) {
                    double a = moment(v, parents[j]);
                    for (int h = 0; h < j; ++h)
                        a -= projection[v][h]*projection[parents[j]][h];
                    projection[v][j] = a / projection[parents[j]][j];
                }
            };
            project(target);
            double variance[max_columns], response[max_columns], single[max_columns];
            std::array<int, max_columns> ranked;
            for (int v = 0; v < p; ++v) {
                project(v);
                double var = moment(v, v), cov = moment(v, target);
                for (int h = 0; h < k; ++h) {
                    var -= projection[v][h]*projection[v][h];
                    cov -= projection[v][h]*projection[target][h];
                }
                variance[v] = std::max(var, 1e-12);
                response[v] = cov;
                single[v] = cov*cov/variance[v];
                ranked[v] = v;
            }
            int anchor_count = std::min(p, final_stage ? p : 10);
            std::partial_sort(ranked.begin(), ranked.begin()+anchor_count, ranked.begin()+p,
                [&](int a, int b) { return single[a] == single[b] ? a < b : single[a] > single[b]; });
            for (int i = 0; i < (final_stage ? 5 : 3); ++i)
                consider(ranked[i], -1);

            struct Pair { double gain; int a, b; };
            std::array<Pair, 6> pairs;
            for (Pair& pair : pairs) pair = {-1, -1, -1};
            int keep = final_stage ? 6 : 3;
            int rank[max_columns];
            std::fill_n(rank, p, p);
            for (int i = 0; i < anchor_count; ++i) rank[ranked[i]] = i;
            for (int i = 0; i < anchor_count; ++i) {
                int a = ranked[i];
                double reverse_var = 1/variance[a];
                for (int b = 0; b < p; ++b) {
                    if (rank[b] <= i) continue;
                    double cov = moment(a, b);
                    for (int h = 0; h < k; ++h)
                        cov -= projection[a][h]*projection[b][h];
                    double cov_over_var = cov*reverse_var;
                    double var_b = std::max(variance[b]-cov*cov_over_var, 1e-12);
                    double residual = response[b]-cov_over_var*response[a];
                    double gain = single[a]+residual*residual/var_b;
                    if (gain <= pairs[keep-1].gain) continue;
                    int position = keep-1;
                    while (position > 0 && gain > pairs[position-1].gain) {
                        pairs[position] = pairs[position-1];
                        --position;
                    }
                    pairs[position] = {gain, a, b};
                }
            }
            for (int i = 0; i < keep && pairs[i].a >= 0; ++i)
                consider(pairs[i].a, pairs[i].b);
        }
        return best;
    }'''+s[b:]
s=s.replace('penalty_z, true, 0','penalty_z, true').replace('penalty_z, false, 0','penalty_z, false')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='network.cpp'
s=open(p).read()
s=s.replace('    Slopes slopes{};\n    std::array', '    Slopes slopes{};\n    Slopes standard_errors{};\n    std::array')
s=s.replace('Fit fit(int target, const Parents& parents, int k, int iterations) const {', 'Fit fit(int target, const Parents& parents, int k, int iterations,\n            bool uncertainty) const {')
s=s.replace('        Fit best;\n        for (int iteration', '        Fit best;\n        double weight_normalizer = 1;\n        for (int iteration')
s=s.replace('            best.slopes = slopes;\n            for', '''            best.slopes = slopes;
            if (uncertainty && iteration > 0) {
                for (int i = 0; i < k && parents[i] >= p; ++i) {
                    double inverse_column[max_parents]{};
                    inverse_column[i] = 1 / L[i][i];
                    double sum_squares = inverse_column[i] * inverse_column[i];
                    for (int j = i+1; j < k; ++j) {
                        double v = 0;
                        for (int h = i; h < j; ++h)
                            v -= L[j][h] * inverse_column[h];
                        inverse_column[j] = v / L[j][j];
                        sum_squares += inverse_column[j] * inverse_column[j];
                    }
                    best.standard_errors[i] = std::sqrt(sum_squares / weight_normalizer);
                }
            }
            weight_normalizer = weight_sum/cohorts;
            for''')
s=s.replace('fit(target, parents, k, iterations)', 'fit(target, parents, k, iterations, final_stage)')
s=s.replace('fit(target, parents, k+(b >= 0 ? 2 : 1), iterations)', 'fit(target, parents, k+(b >= 0 ? 2 : 1), iterations, final_stage)')
s=s.replace('                        double slope = model.slopes[h]*data.scale[p+j]/data.scale[parent];', '''                        double beta = model.slopes[h];
                        double se = model.standard_errors[h];
                        double shrinkage = beta == 0 ? 1.0 : std::max(0.65, 1.0-1.2*(se/beta)*(se/beta));
                        double slope = shrinkage*beta*data.scale[p+j]/data.scale[parent];''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='network.cpp'
s=open(p).read()
s=s.replace('    double penalty_z = log_n + 1.15*std::log(p/3.0);', '''    // Penalize each added slope, with a larger multiplicity adjustment
    // for searches over the wider upstream layer.
    double penalty_z = log_n + 1.15*std::log(p/3.0);''')
s=s.replace('                        double shrinkage = beta == 0 ? 1.0 : std::max(0.65, 1.0-1.2*(se/beta)*(se/beta));', '''                        // Temper the inflation of weak slopes after selection.
                        double relative_error = beta == 0 ? 0 : se/beta;
                        double shrinkage = std::max(0.65, 1.0-1.2*relative_error*relative_error);''')
s=s.replace('''        // The subset minimum gives the best model with parents in any prefix.
        for (unsigned bit = 1; bit < states; bit <<= 1) {
            if (!(possible & bit)) continue;
            for (unsigned base = 0; base < states; base += 2*bit)
                for (unsigned a = base; a < base+bit; ++a)
                    row[a+bit] = std::min(row[a+bit], row[a]);
        }''', '''        // Accumulate support for all parent sets in each possible prefix.
        // A soft minimum lets near-tied models contribute to the order score.
        constexpr double temperature = 1.5;
        for (unsigned bit = 1; bit < states; bit <<= 1) {
            if (!(possible & bit)) continue;
            for (unsigned base = 0; base < states; base += 2*bit) {
                for (unsigned a = base; a < base+bit; ++a) {
                    double low = std::min(row[a+bit], row[a]);
                    double high = std::max(row[a+bit], row[a]);
                    row[a+bit] = low;
                    double gap = high-low;
                    if (gap < 36*temperature)
                        row[a+bit] -= temperature*std::log1p(std::exp(-gap/temperature));
                }
            }
        }''')
s=s.replace('    std::vector<double> best(states, inf);', '''    // Add one transcript at a time. The score of the new transcript
    // depends only on the set of transcripts already placed.
    std::vector<double> best(states, inf);''')
open(p,'w').write(s)
p='order.R'
s=open(p).read().replace('  file.copy(source_file, build_dir)', '''  if (!file.copy(source_file, build_dir)) {
    stop("Could not copy network.cpp to the temporary build directory")
  }''')
open(p,'w').write(s)
PY
