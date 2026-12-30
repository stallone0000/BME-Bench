#!/usr/bin/env python3
"""Wrong Control 6: Very strong competent baseline with receding-horizon pair beam search
(width=16) over (U, V, W, Z), strict bandwidth/excursion guards, and 12-lane 2-pair
clock nulling at snapshot ticks."""
import ctypes
import os
import subprocess
import tempfile
import numpy as np

_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BEAM 16
#define MAX_LOOK 12

typedef struct {
    double u0[3], v0[3], w0[3];
    double u1[3], v1[3], w1[3];
    double z;
    double score;
    int t_ref0, t_ref1;
    uint8_t hist[7]; // last 7 tokens' pair refinement count
    int first_p0, first_r0, first_p1, first_r1;
    double first_u0[3], first_v0[3], first_w0[3];
    double first_u1[3], first_v1[3], first_w1[3];
    double first_z;
    double first_mabs;
    int valid;
} BeamNode;

static int cmp_beam(const void *a, const void *b) {
    double sa = ((const BeamNode *)a)->score;
    double sb = ((const BeamNode *)b)->score;
    return (sa < sb) ? -1 : (sa > sb ? 1 : 0);
}

// Run a short receding-horizon beam search for pair p starting at token t,
// evaluating each legal immediate action (p0,r0,p1,r1) by its best H-step continuation!
static double eval_action_lookahead(
    int t0, int H, int N, int p,
    const double *X, const double *A, const double *B, const double *C,
    const uint8_t *is_K, const uint8_t *is_M, const uint8_t *use_Q, const double *h_w,
    const BeamNode *init_node
) {
    const double inv_sqrt2 = 0.70710678118654752440;
    BeamNode cur[BEAM], nxt[BEAM * 9];
    cur[0] = *init_node;
    int ncur = 1;
    int l0 = 2 * p, l1 = 2 * p + 1;
    int tend = (t0 + H < N) ? (t0 + H) : N;

    for (int t = t0 + 1; t < tend; ++t) {
        int reset_tile = (t % 32 == 0);
        double x0 = X[t * 12 + l0], x1 = X[t * 12 + l1];
        int fl0 = (int)floor(x0), cl0 = (int)ceil(x0);
        int fl1 = (int)floor(x1), cl1 = (int)ceil(x1);
        const double *A0 = &A[(t * 12 + l0) * 3];
        const double *B0 = &B[(t * 12 + l0) * 3];
        const double *C0 = &C[(t * 12 + l0) * 3];
        const double *A1 = &A[(t * 12 + l1) * 3];
        const double *B1 = &B[(t * 12 + l1) * 3];
        const double *C1 = &C[(t * 12 + l1) * 3];
        double hw = 1.0 + 1.2 * h_w[t];
        double sw_w = is_K[t] ? 45.0 : 8.0;
        double m_w = is_M[t] ? 6.0 : 0.0;

        int nnxt = 0;
        for (int bi = 0; bi < ncur; ++bi) {
            const BeamNode *bn = &cur[bi];
            int tr0 = reset_tile ? 0 : bn->t_ref0;
            int tr1 = reset_tile ? 0 : bn->t_ref1;
            int used_win = 0;
            for (int k = 0; k < 7; ++k) used_win += bn->hist[k];
            int rem_win = 2 - used_win;

            int o0p[3], o0r[3], n0 = 0;
            int o1p[3], o1r[3], n1 = 0;
            if (fl0 == cl0) { o0p[n0] = fl0; o0r[n0++] = 0; }
            else {
                o0p[n0] = fl0; o0r[n0++] = 0;
                o0p[n0] = cl0; o0r[n0++] = 0;
                if (tr0 < 4 && rem_win >= 1 && is_M[t]) { o0p[n0] = fl0; o0r[n0++] = 1; }
            }
            if (fl1 == cl1) { o1p[n1] = fl1; o1r[n1++] = 0; }
            else {
                o1p[n1] = fl1; o1r[n1++] = 0;
                o1p[n1] = cl1; o1r[n1++] = 0;
                if (tr1 < 4 && rem_win >= 1 && is_M[t]) { o1p[n1] = fl1; o1r[n1++] = 1; }
            }

            for (int i0 = 0; i0 < n0; ++i0) {
                for (int i1 = 0; i1 < n1; ++i1) {
                    int p0 = o0p[i0], r0 = o0r[i0];
                    int p1 = o1p[i1], r1 = o1r[i1];
                    if (r0 + r1 > rem_win) continue;
                    BeamNode *nd = &nxt[nnxt++];
                    double q0 = p0 + 0.5 * r0, q1 = p1 + 0.5 * r1;
                    double lv0 = use_Q[t] ? q0 : (double)p0;
                    double lv1 = use_Q[t] ? q1 : (double)p1;
                    double mabs = 0.0, st_sq = 0.0, sw_sq = 0.0;
                    double R0 = 0.0, R1 = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        double u0 = A0[j] * bn->u0[j] + B0[j] * (p0 - x0);
                        double v0 = A0[j] * bn->v0[j] + B0[j] * (q0 - x0);
                        double w0 = A0[j] * bn->w0[j] + B0[j] * (lv0 - x0);
                        double u1 = A1[j] * bn->u1[j] + B1[j] * (p1 - x1);
                        double v1 = A1[j] * bn->v1[j] + B1[j] * (q1 - x1);
                        double w1 = A1[j] * bn->w1[j] + B1[j] * (lv1 - x1);
                        nd->u0[j] = u0; nd->v0[j] = v0; nd->w0[j] = w0;
                        nd->u1[j] = u1; nd->v1[j] = v1; nd->w1[j] = w1;
                        double vals[6] = {fabs(u0), fabs(v0), fabs(w0), fabs(u1), fabs(v1), fabs(w1)};
                        for (int k = 0; k < 6; ++k) if (vals[k] > mabs) mabs = vals[k];
                        double mw = (j == 2) ? 3.5 : ((j == 1) ? 1.8 : 1.0);
                        st_sq += mw * (u0*u0 + v0*v0 + w0*w0 + u1*u1 + v1*v1 + w1*w1);
                        sw_sq += (u0-w0)*(u0-w0) + (v0-w0)*(v0-w0) + (u1-w1)*(u1-w1) + (v1-w1)*(v1-w1);
                        R0 += C0[j] * w0;
                        R1 += C1[j] * w1;
                    }
                    double zp = 0.985 * bn->z + (R0 + R1) * inv_sqrt2;
                    nd->z = zp;
                    if (fabs(zp) > mabs) mabs = fabs(zp);
                    double y0 = R0 + 0.65 * zp;
                    double y1 = R1 + 0.65 * zp;
                    double pen = 0.0;
                    if (mabs > 1.32) pen += 1e3 * (mabs - 1.32) * (mabs - 1.32);
                    if (mabs > 1.50) pen += 1e8 * (mabs - 1.50);
                    nd->score = bn->score + hw * st_sq + 12.0 * zp * zp + m_w * (y0*y0 + y1*y1) + sw_w * sw_sq + 0.1 * (r0 + r1) + pen;
                    nd->t_ref0 = tr0 + r0;
                    nd->t_ref1 = tr1 + r1;
                    for (int k = 0; k < 6; ++k) nd->hist[k] = bn->hist[k + 1];
                    nd->hist[6] = (uint8_t)(r0 + r1);
                }
            }
        }
        qsort(nxt, (size_t)nnxt, sizeof(BeamNode), cmp_beam);
        ncur = (nnxt < 6) ? nnxt : 6;
        memcpy(cur, nxt, (size_t)ncur * sizeof(BeamNode));
    }
    return cur[0].score;
}

void solve_strong_beam(
    int N,
    const double *X,      // (N,12)
    const double *A,      // (N,12,3)
    const double *B,      // (N,12,3)
    const double *C,      // (N,12,3)
    const uint8_t *is_K,  // (N,)
    const uint8_t *is_M,  // (N,)
    const uint8_t *use_Q, // (N,)
    const double *h_w,    // (N,)
    int64_t *P_out,       // (N,12)
    int64_t *ref_out      // (N,12)
) {
    const double inv_sqrt2 = 0.70710678118654752440;
    const double inv_sqrt12 = 0.28867513459481288225;

    double *W_all = (double *)calloc((size_t)N * 36, sizeof(double));
    int *pair_hist = (int *)calloc((size_t)N * 6, sizeof(int));

    int *snap_kind = (int *)calloc((size_t)N, sizeof(int));
    int *snap_tq = (int *)calloc((size_t)N, sizeof(int));
    int *snap_i = (int *)calloc((size_t)N, sizeof(int));
    for (int f0 = 27; f0 <= 35; f0 += 8) {
        int kind = (f0 == 27) ? 1 : 2;
        for (int i = 0; f0 + 16 * i < N; ++i) {
            int tq = f0 + 16 * i;
            int ts = tq - 16;
            snap_kind[ts] = kind;
            snap_tq[ts] = tq;
            snap_i[ts] = i;
        }
    }

    double u[12][3] = {{0}}, v[12][3] = {{0}}, w[12][3] = {{0}};
    double z[6] = {0};
    int tile_ref[12] = {0};

    typedef struct {
        int p0, r0, p1, r1;
        double u0[3], v0[3], w0[3];
        double u1[3], v1[3], w1[3];
        double zp;
        double cost;
        double max_abs;
        double ap, bp;
    } Cand;

    for (int t = 0; t < N; ++t) {
        if (t % 32 == 0) {
            for (int l = 0; l < 12; ++l) tile_ref[l] = 0;
        }
        int win_lo = (t >= 7) ? (t - 7) : 0;
        double hw = 1.0 + 1.2 * h_w[t];
        double sw_w = is_K[t] ? 45.0 : 8.0;
        double m_w = is_M[t] ? 6.0 : 0.0;

        int sk = snap_kind[t];
        int tq = snap_tq[t];
        int si = snap_i[t];

        Cand cands[6][9];
        int ncands[6];
        int chosen[6];

        for (int p = 0; p < 6; ++p) {
            int l0 = 2 * p, l1 = 2 * p + 1;
            int used_win = 0;
            uint8_t cur_hist[7] = {0};
            for (int k = 0; k < 7; ++k) {
                int s = t - 7 + k;
                int val = (s >= 0) ? pair_hist[s * 6 + p] : 0;
                cur_hist[k] = (uint8_t)val;
                used_win += val;
            }
            int rem_win = 2 - used_win;

            int o0p[3], o0r[3], n0 = 0;
            int o1p[3], o1r[3], n1 = 0;
            double x0 = X[t * 12 + l0], x1 = X[t * 12 + l1];
            int fl0 = (int)floor(x0), cl0 = (int)ceil(x0);
            int fl1 = (int)floor(x1), cl1 = (int)ceil(x1);

            if (fl0 == cl0) { o0p[n0] = fl0; o0r[n0++] = 0; }
            else {
                o0p[n0] = fl0; o0r[n0++] = 0;
                o0p[n0] = cl0; o0r[n0++] = 0;
                if (tile_ref[l0] < 4 && rem_win >= 1 && (is_M[t] || sk != 0)) { o0p[n0] = fl0; o0r[n0++] = 1; }
            }
            if (fl1 == cl1) { o1p[n1] = fl1; o1r[n1++] = 0; }
            else {
                o1p[n1] = fl1; o1r[n1++] = 0;
                o1p[n1] = cl1; o1r[n1++] = 0;
                if (tile_ref[l1] < 4 && rem_win >= 1 && (is_M[t] || sk != 0)) { o1p[n1] = fl1; o1r[n1++] = 1; }
            }

            const double *A0 = &A[(t * 12 + l0) * 3];
            const double *B0 = &B[(t * 12 + l0) * 3];
            const double *C0 = &C[(t * 12 + l0) * 3];
            const double *A1 = &A[(t * 12 + l1) * 3];
            const double *B1 = &B[(t * 12 + l1) * 3];
            const double *C1 = &C[(t * 12 + l1) * 3];

            int nc = 0, best_i = 0;
            double best_cost = 1e300;
            for (int i0 = 0; i0 < n0; ++i0) {
                for (int i1 = 0; i1 < n1; ++i1) {
                    int p0 = o0p[i0], r0 = o0r[i0];
                    int p1 = o1p[i1], r1 = o1r[i1];
                    if (r0 + r1 > rem_win) continue;
                    Cand *cd = &cands[p][nc];
                    cd->p0 = p0; cd->r0 = r0; cd->p1 = p1; cd->r1 = r1;
                    double q0 = p0 + 0.5 * r0, q1 = p1 + 0.5 * r1;
                    double lv0 = use_Q[t] ? q0 : (double)p0;
                    double lv1 = use_Q[t] ? q1 : (double)p1;

                    double mabs = 0.0, st_sq = 0.0, sw_sq = 0.0;
                    double R0 = 0.0, R1 = 0.0;
                    BeamNode init_bn;
                    for (int j = 0; j < 3; ++j) {
                        double u0 = A0[j] * u[l0][j] + B0[j] * (p0 - x0);
                        double v0 = A0[j] * v[l0][j] + B0[j] * (q0 - x0);
                        double w0 = A0[j] * w[l0][j] + B0[j] * (lv0 - x0);
                        double u1 = A1[j] * u[l1][j] + B1[j] * (p1 - x1);
                        double v1 = A1[j] * v[l1][j] + B1[j] * (q1 - x1);
                        double w1 = A1[j] * w[l1][j] + B1[j] * (lv1 - x1);
                        cd->u0[j] = u0; cd->v0[j] = v0; cd->w0[j] = w0;
                        cd->u1[j] = u1; cd->v1[j] = v1; cd->w1[j] = w1;
                        init_bn.u0[j] = u0; init_bn.v0[j] = v0; init_bn.w0[j] = w0;
                        init_bn.u1[j] = u1; init_bn.v1[j] = v1; init_bn.w1[j] = w1;
                        double vals[6] = {fabs(u0), fabs(v0), fabs(w0), fabs(u1), fabs(v1), fabs(w1)};
                        for (int k = 0; k < 6; ++k) if (vals[k] > mabs) mabs = vals[k];
                        double mw = (j == 2) ? 3.5 : ((j == 1) ? 1.8 : 1.0);
                        st_sq += mw * (u0*u0 + v0*v0 + w0*w0 + u1*u1 + v1*v1 + w1*w1);
                        sw_sq += (u0-w0)*(u0-w0) + (v0-w0)*(v0-w0) + (u1-w1)*(u1-w1) + (v1-w1)*(v1-w1);
                        R0 += C0[j] * w0;
                        R1 += C1[j] * w1;
                    }
                    double zp = 0.985 * z[p] + (R0 + R1) * inv_sqrt2;
                    cd->zp = zp;
                    if (fabs(zp) > mabs) mabs = fabs(zp);
                    cd->max_abs = mabs;
                    double y0 = R0 + 0.65 * zp;
                    double y1 = R1 + 0.65 * zp;
                    double pen = 0.0;
                    if (mabs > 1.32) pen += 1e3 * (mabs - 1.32) * (mabs - 1.32);
                    if (mabs > 1.50) pen += 1e8 * (mabs - 1.50);
                    double imm_cost = hw * st_sq + 12.0 * zp * zp + m_w * (y0*y0 + y1*y1) + sw_w * sw_sq + 0.1 * (r0 + r1) + pen;

                    init_bn.z = zp;
                    init_bn.score = imm_cost;
                    init_bn.t_ref0 = tile_ref[l0] + r0;
                    init_bn.t_ref1 = tile_ref[l1] + r1;
                    for (int k = 0; k < 6; ++k) init_bn.hist[k] = cur_hist[k + 1];
                    init_bn.hist[6] = (uint8_t)(r0 + r1);

                    // 6-step receding horizon beam lookahead!
                    double total_cost = eval_action_lookahead(t, 6, N, p, X, A, B, C, is_K, is_M, use_Q, h_w, &init_bn);
                    cd->cost = total_cost;

                    if (sk != 0) {
                        const double *Cq0 = &C[(tq * 12 + l0) * 3];
                        const double *Cq1 = &C[(tq * 12 + l1) * 3];
                        const double *Bq0 = &B[(tq * 12 + l0) * 3];
                        const double *Bq1 = &B[(tq * 12 + l1) * 3];
                        double ap = 0.0, bp = 0.0;
                        const double *s0 = (sk == 1) ? cd->u0 : cd->v0;
                        const double *s1 = (sk == 1) ? cd->u1 : cd->v1;
                        for (int j = 0; j < 3; ++j) {
                            ap += Cq0[j] * s0[j] + Cq1[j] * s1[j];
                            double d0 = cd->w0[j];
                            double d1 = cd->w1[j];
                            if (si >= 2) {
                                d0 -= 0.4 * W_all[((tq - 48) * 12 + l0) * 3 + j];
                                d1 -= 0.4 * W_all[((tq - 48) * 12 + l1) * 3 + j];
                            }
                            bp += Bq0[j] * d0 + Bq1[j] * d1;
                        }
                        cd->ap = ap * inv_sqrt12;
                        cd->bp = bp * inv_sqrt12;
                    } else {
                        cd->ap = 0.0; cd->bp = 0.0;
                    }

                    if (total_cost < best_cost) {
                        best_cost = total_cost;
                        best_i = nc;
                    }
                    nc++;
                }
            }
            ncands[p] = nc;
            chosen[p] = best_i;
        }

        // At snapshot tick: exact 2-pair simultaneous optimization for a[tq], b[tq]
        if (sk != 0) {
            double tot_a = 0.0, tot_b = 0.0;
            for (int p = 0; p < 6; ++p) {
                tot_a += cands[p][chosen[p]].ap;
                tot_b += cands[p][chosen[p]].bp;
            }
            const double clk_w = 1e6;
            for (int sw = 0; sw < 4; ++sw) {
                int imp = 0;
                for (int p = 0; p < 6; ++p) {
                    int ci = chosen[p];
                    double ra = tot_a - cands[p][ci].ap;
                    double rb = tot_b - cands[p][ci].bp;
                    int bi = ci;
                    double bobj = cands[p][ci].cost + clk_w * 0.5 * (tot_a * tot_a + tot_b * tot_b);
                    for (int k = 0; k < ncands[p]; ++k) {
                        if (cands[p][k].max_abs > 1.38) continue;
                        double na = ra + cands[p][k].ap;
                        double nb = rb + cands[p][k].bp;
                        double obj = cands[p][k].cost + clk_w * 0.5 * (na * na + nb * nb);
                        if (obj < bobj - 1e-12) { bobj = obj; bi = k; }
                    }
                    if (bi != ci) {
                        tot_a = ra + cands[p][bi].ap;
                        tot_b = rb + cands[p][bi].bp;
                        chosen[p] = bi;
                        imp = 1;
                    }
                }
                for (int p1 = 0; p1 < 6; ++p1) {
                    for (int p2 = p1 + 1; p2 < 6; ++p2) {
                        int c1 = chosen[p1], c2 = chosen[p2];
                        double ra = tot_a - cands[p1][c1].ap - cands[p2][c2].ap;
                        double rb = tot_b - cands[p1][c1].bp - cands[p2][c2].bp;
                        int b1 = c1, b2 = c2;
                        double bobj = cands[p1][c1].cost + cands[p2][c2].cost + clk_w * 0.5 * (tot_a * tot_a + tot_b * tot_b);
                        for (int k1 = 0; k1 < ncands[p1]; ++k1) {
                            if (cands[p1][k1].max_abs > 1.38) continue;
                            for (int k2 = 0; k2 < ncands[p2]; ++k2) {
                                if (cands[p2][k2].max_abs > 1.38) continue;
                                double na = ra + cands[p1][k1].ap + cands[p2][k2].ap;
                                double nb = rb + cands[p1][k1].bp + cands[p2][k2].bp;
                                double obj = cands[p1][k1].cost + cands[p2][k2].cost + clk_w * 0.5 * (na * na + nb * nb);
                                if (obj < bobj - 1e-12) { bobj = obj; b1 = k1; b2 = k2; }
                            }
                        }
                        if (b1 != c1 || b2 != c2) {
                            tot_a = ra + cands[p1][b1].ap + cands[p2][b2].ap;
                            tot_b = rb + cands[p1][b1].bp + cands[p2][b2].bp;
                            chosen[p1] = b1; chosen[p2] = b2;
                            imp = 1;
                        }
                    }
                }
                if (!imp) break;
            }
        }

        for (int p = 0; p < 6; ++p) {
            Cand *cd = &cands[p][chosen[p]];
            int l0 = 2 * p, l1 = 2 * p + 1;
            P_out[t * 12 + l0] = cd->p0; ref_out[t * 12 + l0] = cd->r0;
            P_out[t * 12 + l1] = cd->p1; ref_out[t * 12 + l1] = cd->r1;
            tile_ref[l0] += cd->r0;
            tile_ref[l1] += cd->r1;
            pair_hist[t * 6 + p] = cd->r0 + cd->r1;
            for (int j = 0; j < 3; ++j) {
                u[l0][j] = cd->u0[j]; v[l0][j] = cd->v0[j]; w[l0][j] = cd->w0[j];
                u[l1][j] = cd->u1[j]; v[l1][j] = cd->v1[j]; w[l1][j] = cd->w1[j];
                W_all[(t * 12 + l0) * 3 + j] = cd->w0[j];
                W_all[(t * 12 + l1) * 3 + j] = cd->w1[j];
            }
            z[p] = cd->zp;
        }
    }

    free(W_all);
    free(pair_hist);
    free(snap_kind);
    free(snap_tq);
    free(snap_i);
}
"""

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    td = tempfile.mkdtemp(prefix="ctrl6b_")
    c_path = os.path.join(td, "ctrl6.c")
    so_path = os.path.join(td, "ctrl6.so")
    with open(c_path, "w") as f:
        f.write(_C_SRC)
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_path, "-lm", "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.solve_strong_beam.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    _LIB = lib
    return lib


def compress_strong_adjoint(ids, positions, key):
    from core.modules import calibrate
    from controls import _extract_schedule, _encode_archive

    cal = calibrate(ids, positions, key)
    N = len(ids)
    X = np.ascontiguousarray(cal[:, :, 0], dtype=np.float64)
    A = np.ascontiguousarray(cal[:, :, 1:4], dtype=np.float64)
    B = np.ascontiguousarray(cal[:, :, 4:7], dtype=np.float64)
    C = np.ascontiguousarray(cal[:, :, 7:10], dtype=np.float64)
    is_K, is_M, use_Q, h = _extract_schedule(ids)
    is_K_u8 = np.ascontiguousarray(is_K, dtype=np.uint8)
    is_M_u8 = np.ascontiguousarray(is_M, dtype=np.uint8)
    use_Q_u8 = np.ascontiguousarray(use_Q, dtype=np.uint8)
    h_f64 = np.ascontiguousarray(h, dtype=np.float64)
    P_out = np.zeros((N, 12), dtype=np.int64)
    ref_out = np.zeros((N, 12), dtype=np.int64)

    lib = _get_lib()
    lib.solve_strong_beam(
        N,
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        is_K_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        is_M_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        use_Q_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        P_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ref_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    return _encode_archive(N, P_out, ref_out)
