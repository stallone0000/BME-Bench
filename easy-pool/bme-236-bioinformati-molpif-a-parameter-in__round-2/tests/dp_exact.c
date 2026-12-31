#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 14
#define NEG_INF (-1e300)

/*
 * Exact potential-shifted Held-Karp dynamic programming for one trajectory h.
 * Computes exact log partition function, unary marginals P(A[i] = a | h),
 * and pairwise bond marginals P(G[A[i], A[j]] = 1 | h) with zero overflow/underflow.
 */
int exact_dp_traj(
    int N,
    const double *unary,
    const uint8_t *pair_ok,
    const double *pair_ll,
    const uint8_t *G,
    double *out_logZ,
    double *out_mass,
    double *out_bonds
) {
    if (N < 2 || N > MAXN) return 0;
    const size_t n_u = (size_t)N;
    const size_t M = (size_t)1u << n_u;
    const size_t full = M - 1u;
    const size_t stride = n_u;

    memset(out_mass, 0, n_u * n_u * sizeof(double));
    memset(out_bonds, 0, n_u * n_u * sizeof(double));
    *out_logZ = NEG_INF;

    int *masks_by_k = (int *)malloc(M * sizeof(int));
    int count_k[MAXN + 1];
    int offset_k[MAXN + 2];
    memset(count_k, 0, sizeof(count_k));
    for (size_t m = 1; m < M; m++) {
        count_k[__builtin_popcount((unsigned)m)]++;
    }
    offset_k[1] = 0;
    for (int k = 1; k <= N; k++) {
        offset_k[k + 1] = offset_k[k] + count_k[k];
    }
    int cur_k[MAXN + 1];
    memcpy(cur_k, offset_k, (size_t)(N + 1) * sizeof(int));
    for (size_t m = 1; m < M; m++) {
        int k = __builtin_popcount((unsigned)m);
        masks_by_k[cur_k[k]++] = (int)m;
    }

    const size_t nstates = M * n_u;
    uint8_t *f_ok = (uint8_t *)calloc(nstates, 1);
    uint8_t *valid = (uint8_t *)calloc(nstates, 1);
    double *phi = (double *)malloc(nstates * sizeof(double));
    double *alpha = (double *)calloc(nstates, sizeof(double));
    double *beta = (double *)calloc(nstates, sizeof(double));
    for (size_t idx = 0; idx < nstates; idx++) phi[idx] = NEG_INF;

    /* 1. Forward reachability */
    for (int a = 0; a < N; a++) {
        f_ok[((size_t)1u << a) * stride + (size_t)a] = 1;
    }
    for (int step = 0; step < N - 1; step++) {
        int k = step + 1;
        const uint8_t *pok = pair_ok + (size_t)step * n_u * n_u;
        for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
            size_t m = (size_t)masks_by_k[idx];
            uint8_t *row = f_ok + m * stride;
            unsigned rem = (unsigned)(full ^ m);
            for (int u = 0; u < N; u++) {
                if (!row[u]) continue;
                const uint8_t *pu = pok + (size_t)u * n_u;
                unsigned r = rem;
                while (r) {
                    int v = __builtin_ctz(r);
                    r &= r - 1u;
                    if (pu[v]) {
                        f_ok[(m | ((size_t)1u << v)) * stride + (size_t)v] = 1;
                    }
                }
            }
        }
    }

    /* 2. Backward reachability + max-plus potential phi(m, u) */
    int any_full = 0;
    for (int u = 0; u < N; u++) {
        size_t s = full * stride + (size_t)u;
        if (f_ok[s]) {
            valid[s] = 1;
            phi[s] = 0.0;
            any_full = 1;
        }
    }
    if (!any_full) {
        free(masks_by_k); free(f_ok); free(valid); free(phi); free(alpha); free(beta);
        return 0;
    }

    for (int step = N - 2; step >= 0; step--) {
        int k = step + 1;
        const uint8_t *pok = pair_ok + (size_t)step * n_u * n_u;
        const double *pll = pair_ll + (size_t)step * n_u * n_u;
        const double *unext = unary + (size_t)(step + 1) * n_u;
        for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
            size_t m = (size_t)masks_by_k[idx];
            const uint8_t *frow = f_ok + m * stride;
            uint8_t *vrow = valid + m * stride;
            double *prow = phi + m * stride;
            unsigned rem = (unsigned)(full ^ m);
            for (int u = 0; u < N; u++) {
                if (!frow[u]) continue;
                const uint8_t *pu = pok + (size_t)u * n_u;
                const double *lu = pll + (size_t)u * n_u;
                double best = NEG_INF;
                int ok = 0;
                unsigned r = rem;
                while (r) {
                    int v = __builtin_ctz(r);
                    r &= r - 1u;
                    if (!pu[v]) continue;
                    size_t ns = (m | ((size_t)1u << v)) * stride + (size_t)v;
                    if (!valid[ns]) continue;
                    double cand = lu[v] + unext[v] + phi[ns];
                    if (!ok || cand > best) {
                        best = cand;
                        ok = 1;
                    }
                }
                if (ok) {
                    vrow[u] = 1;
                    prow[u] = best;
                }
            }
        }
    }

    double M_star = NEG_INF;
    for (int a = 0; a < N; a++) {
        size_t s = ((size_t)1u << a) * stride + (size_t)a;
        if (valid[s]) {
            double val = unary[a] + phi[s];
            if (val > M_star) M_star = val;
        }
    }

    /* 3. Potential-shifted forward pass */
    for (int a = 0; a < N; a++) {
        size_t s = ((size_t)1u << a) * stride + (size_t)a;
        if (valid[s]) {
            double d = unary[a] + phi[s] - M_star;
            if (d > -745.0) alpha[s] = exp(d);
        }
    }
    for (int step = 0; step < N - 1; step++) {
        int k = step + 1;
        const uint8_t *pok = pair_ok + (size_t)step * n_u * n_u;
        const double *pll = pair_ll + (size_t)step * n_u * n_u;
        const double *unext = unary + (size_t)(step + 1) * n_u;
        for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
            size_t m = (size_t)masks_by_k[idx];
            const uint8_t *vrow = valid + m * stride;
            const double *prow = phi + m * stride;
            const double *arow = alpha + m * stride;
            unsigned rem = (unsigned)(full ^ m);
            for (int u = 0; u < N; u++) {
                if (!vrow[u]) continue;
                double au = arow[u];
                if (au == 0.0) continue;
                double pu_phi = prow[u];
                const uint8_t *pu = pok + (size_t)u * n_u;
                const double *lu = pll + (size_t)u * n_u;
                unsigned r = rem;
                while (r) {
                    int v = __builtin_ctz(r);
                    r &= r - 1u;
                    if (!pu[v]) continue;
                    size_t ns = (m | ((size_t)1u << v)) * stride + (size_t)v;
                    if (!valid[ns]) continue;
                    double d = lu[v] + unext[v] + phi[ns] - pu_phi;
                    if (d > -745.0) alpha[ns] += au * exp(d);
                }
            }
        }
    }

    double Z_shifted = 0.0;
    for (int u = 0; u < N; u++) {
        Z_shifted += alpha[full * stride + (size_t)u];
    }
    if (Z_shifted <= 0.0) {
        free(masks_by_k); free(f_ok); free(valid); free(phi); free(alpha); free(beta);
        return 0;
    }
    *out_logZ = M_star + log(Z_shifted);
    double invZ = 1.0 / Z_shifted;

    /* 4. Potential-shifted backward pass + unary marginals */
    for (int u = 0; u < N; u++) {
        size_t s = full * stride + (size_t)u;
        if (valid[s]) {
            beta[s] = 1.0;
            out_mass[(size_t)(N - 1) * n_u + (size_t)u] += alpha[s] * invZ;
        }
    }
    for (int step = N - 2; step >= 0; step--) {
        int k = step + 1;
        const uint8_t *pok = pair_ok + (size_t)step * n_u * n_u;
        const double *pll = pair_ll + (size_t)step * n_u * n_u;
        const double *unext = unary + (size_t)(step + 1) * n_u;
        for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
            size_t m = (size_t)masks_by_k[idx];
            const uint8_t *vrow = valid + m * stride;
            const double *prow = phi + m * stride;
            const double *arow = alpha + m * stride;
            double *brow = beta + m * stride;
            unsigned rem = (unsigned)(full ^ m);
            for (int u = 0; u < N; u++) {
                if (!vrow[u]) continue;
                double pu_phi = prow[u];
                const uint8_t *pu = pok + (size_t)u * n_u;
                const double *lu = pll + (size_t)u * n_u;
                double acc = 0.0;
                unsigned r = rem;
                while (r) {
                    int v = __builtin_ctz(r);
                    r &= r - 1u;
                    if (!pu[v]) continue;
                    size_t ns = (m | ((size_t)1u << v)) * stride + (size_t)v;
                    if (!valid[ns]) continue;
                    double bv = beta[ns];
                    if (bv == 0.0) continue;
                    double d = lu[v] + unext[v] + phi[ns] - pu_phi;
                    if (d > -745.0) acc += exp(d) * bv;
                }
                brow[u] = acc;
                out_mass[(size_t)step * n_u + (size_t)u] += arow[u] * acc * invZ;
            }
        }
    }

    /* 5. Exact bond marginals bonds[i][j] */
    int has_edge[MAXN];
    int any_edge = 0;
    for (int a = 0; a < N; a++) {
        has_edge[a] = 0;
        for (int b = 0; b < N; b++) {
            if (G[(size_t)a * n_u + (size_t)b]) { has_edge[a] = 1; any_edge = 1; }
        }
    }

    if (any_edge) {
        int *mask_to_local = (int *)malloc(M * sizeof(int));
        int max_cnt = 0;
        for (int k = 1; k <= N; k++) {
            if (count_k[k] > max_cnt) max_cnt = count_k[k];
            for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
                mask_to_local[masks_by_k[idx]] = idx - offset_k[k];
            }
        }
        size_t layer_sz = (size_t)max_cnt * n_u * n_u;
        double *dp_cur = (double *)malloc(layer_sz * sizeof(double));
        double *dp_nxt = (double *)malloc(layer_sz * sizeof(double));
        double thresh = 1e-18 * Z_shifted;

        for (int a = 0; a < N; a++) {
            if (!has_edge[a]) continue;
            const uint8_t *Ga = G + (size_t)a * n_u;
            size_t bit_a = (size_t)1u << a;

            memset(dp_cur, 0, (size_t)count_k[1] * n_u * n_u * sizeof(double));
            {
                size_t s0 = bit_a * stride + (size_t)a;
                if (valid[s0] && alpha[s0] * beta[s0] > thresh) {
                    int loc = mask_to_local[bit_a];
                    dp_cur[((size_t)loc * n_u + (size_t)a) * n_u + 0] = alpha[s0];
                }
            }

            for (int step = 0; step < N - 1; step++) {
                int k = step + 1;
                int kn = k + 1;
                memset(dp_nxt, 0, (size_t)count_k[kn] * n_u * n_u * sizeof(double));

                const uint8_t *pok = pair_ok + (size_t)step * n_u * n_u;
                const double *pll = pair_ll + (size_t)step * n_u * n_u;
                const double *unext = unary + (size_t)(step + 1) * n_u;

                for (int idx = offset_k[k]; idx < offset_k[k + 1]; idx++) {
                    size_t m = (size_t)masks_by_k[idx];
                    if (!(m & bit_a)) continue;
                    int loc = idx - offset_k[k];
                    const uint8_t *vrow = valid + m * stride;
                    const double *prow = phi + m * stride;
                    unsigned rem = (unsigned)(full ^ m);

                    for (int u = 0; u < N; u++) {
                        if (!vrow[u]) continue;
                        double bu = beta[m * stride + (size_t)u];
                        if (bu == 0.0) continue;
                        const double *src = dp_cur + ((size_t)loc * n_u + (size_t)u) * n_u;
                        int nonzero = 0;
                        for (int i = 0; i <= step; i++) {
                            if (src[i] * bu > thresh) { nonzero = 1; break; }
                        }
                        if (!nonzero) continue;

                        double pu_phi = prow[u];
                        const uint8_t *pu = pok + (size_t)u * n_u;
                        const double *lu = pll + (size_t)u * n_u;
                        unsigned r = rem;
                        while (r) {
                            int v = __builtin_ctz(r);
                            r &= r - 1u;
                            if (!pu[v]) continue;
                            size_t nm = m | ((size_t)1u << v);
                            size_t ns = nm * stride + (size_t)v;
                            if (!valid[ns] || beta[ns] == 0.0) continue;
                            double d = lu[v] + unext[v] + phi[ns] - pu_phi;
                            if (d <= -45.0) continue;
                            double w = exp(d);
                            int nloc = mask_to_local[nm];
                            double *dst = dp_nxt + ((size_t)nloc * n_u + (size_t)v) * n_u;
                            for (int i = 0; i <= step; i++) dst[i] += src[i] * w;
                        }
                    }
                }

                int j = step + 1;
                for (int idx = offset_k[kn]; idx < offset_k[kn + 1]; idx++) {
                    size_t m = (size_t)masks_by_k[idx];
                    if (!(m & bit_a)) continue;
                    int nloc = idx - offset_k[kn];
                    size_t sa = m * stride + (size_t)a;
                    if (valid[sa] && alpha[sa] * beta[sa] > thresh) {
                        dp_nxt[((size_t)nloc * n_u + (size_t)a) * n_u + (size_t)j] = alpha[sa];
                    }
                    for (int b = 0; b < N; b++) {
                        if (!Ga[b]) continue;
                        size_t sb = m * stride + (size_t)b;
                        if (!valid[sb]) continue;
                        double bb = beta[sb];
                        if (bb == 0.0) continue;
                        const double *vec = dp_nxt + ((size_t)nloc * n_u + (size_t)b) * n_u;
                        double sc = bb * invZ;
                        for (int i = 0; i < j; i++) {
                            if (vec[i] != 0.0) {
                                out_bonds[(size_t)i * n_u + (size_t)j] += vec[i] * sc;
                            }
                        }
                    }
                }

                double *tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
            }
        }

        for (int i = 0; i < N; i++) {
            out_bonds[(size_t)i * n_u + (size_t)i] = 0.0;
            for (int j = i + 1; j < N; j++) {
                out_bonds[(size_t)j * n_u + (size_t)i] = out_bonds[(size_t)i * n_u + (size_t)j];
            }
        }

        free(mask_to_local);
        free(dp_cur);
        free(dp_nxt);
    }

    free(masks_by_k);
    free(f_ok);
    free(valid);
    free(phi);
    free(alpha);
    free(beta);
    return 1;
}
