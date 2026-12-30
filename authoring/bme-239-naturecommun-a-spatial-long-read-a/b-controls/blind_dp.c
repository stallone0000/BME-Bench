/* Fast quality-aware Pair-HMM DP kernels for Role B blind calibration solver. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define NEG_INF (-1e9f)

/* Exact CONTRACT.md emission log-probabilities:
   Match: q in 9..23 uniform (1/15), else impossible
   Sub:   q in 5..16 uniform (1/12) * 1/3, else impossible
   Ins:   q in 5..15 uniform (1/11) * 1/4, else impossible
   Del:   p_del
*/
static inline float match_score(uint8_t a, uint8_t b, int q,
                                float lp_m, float lp_s) {
    if (a == b) {
        if (q >= 9 && q <= 23) return lp_m;
        return -18.0f;
    } else {
        if (q >= 5 && q <= 16) return lp_s;
        return -18.0f;
    }
}

static inline float ins_score(int q, float lp_i) {
    if (q >= 5 && q <= 15) return lp_i;
    return -18.0f;
}

/* Semi-global alignment of pattern (len M) into seq[0..N-1] (len N).
   Free start and free end in seq.
   Returns best score, writes best_start and best_end (exclusive) in seq. */
float align_linker(const uint8_t *seq, const int *qual, int N,
                   const uint8_t *pat, int M,
                   int *out_start, int *out_end) {
    const float lp_m = logf(0.955f / 15.0f);
    const float lp_s = logf(0.030f / 36.0f);
    const float lp_i = logf(0.015f / 44.0f);
    const float lp_d = logf(0.015f);
    /* Null emission score per seq base so score is log-odds against random background! */
    const float lp_bg = logf(0.25f / 15.0f);

    float dp[24][80];
    int st[24][80];
    for (int j = 0; j <= N; ++j) {
        dp[0][j] = 0.0f;
        st[0][j] = j;
    }
    for (int i = 1; i <= M; ++i) {
        dp[i][0] = i * lp_d;
        st[i][0] = 0;
        for (int j = 1; j <= N; ++j) {
            float s_diag = dp[i - 1][j - 1] + match_score(seq[j - 1], pat[i - 1], qual[j - 1], lp_m, lp_s) - lp_bg;
            float s_up   = dp[i - 1][j] + lp_d;
            float s_left = dp[i][j - 1] + ins_score(qual[j - 1], lp_i) - lp_bg;
            float best = s_diag;
            int bs = st[i - 1][j - 1];
            if (s_up > best) { best = s_up; bs = st[i - 1][j]; }
            if (s_left > best) { best = s_left; bs = st[i][j - 1]; }
            dp[i][j] = best;
            st[i][j] = bs;
        }
    }
    float best = NEG_INF;
    int bi = 0, bj = 0;
    for (int j = 1; j <= N; ++j) {
        if (dp[M][j] > best) {
            best = dp[M][j];
            bi = st[M][j];
            bj = j;
        }
    }
    *out_start = bi;
    *out_end = bj;
    return best;
}

/* Score left segment seq[0..L-1] against template pat[0..M-1] (e.g. primer_tail + B_L)
   with FREE prefix truncation at any template index 0..M!
   Must consume ALL of seq[0..L-1] and end at template M. */
float score_left_prefix_free(const uint8_t *seq, const int *qual, int L,
                             const uint8_t *pat, int M) {
    if (L == 0) return 0.0f;
    const float lp_m = logf(0.955f / 15.0f);
    const float lp_s = logf(0.030f / 36.0f);
    const float lp_i = logf(0.015f / 44.0f);
    const float lp_d = logf(0.015f);

    /* dp[i][j]: align pat[cut..i-1] to seq[0..j-1] */
    float prev[48], curr[48];
    /* j = 0: free to start at any i in 0..M */
    for (int j = 1; j <= L; ++j) prev[j] = NEG_INF;
    prev[0] = 0.0f;

    for (int i = 1; i <= M; ++i) {
        curr[0] = 0.0f; /* free truncation before template pos i! */
        for (int j = 1; j <= L; ++j) {
            float s_diag = prev[j - 1] + match_score(seq[j - 1], pat[i - 1], qual[j - 1], lp_m, lp_s);
            float s_up   = prev[j] + lp_d;
            float s_left = curr[j - 1] + ins_score(qual[j - 1], lp_i);
            float best = s_diag;
            if (s_up > best) best = s_up;
            if (s_left > best) best = s_left;
            curr[j] = best;
        }
        memcpy(prev, curr, (L + 1) * sizeof(float));
    }
    return prev[L];
}

/* Score right segment pat (len 6) starting at seq[0] and ending at each j in 0..L.
   Writes out_scores[j] for j = 0..L. */
void score_right_prefix(const uint8_t *seq, const int *qual, int L,
                        const uint8_t *pat, int M, float *out_scores) {
    const float lp_m = logf(0.955f / 15.0f);
    const float lp_s = logf(0.030f / 36.0f);
    const float lp_i = logf(0.015f / 44.0f);
    const float lp_d = logf(0.015f);

    float prev[32], curr[32];
    prev[0] = 0.0f;
    for (int j = 1; j <= L; ++j) {
        prev[j] = prev[j - 1] + ins_score(qual[j - 1], lp_i);
    }
    for (int i = 1; i <= M; ++i) {
        curr[0] = prev[0] + lp_d;
        for (int j = 1; j <= L; ++j) {
            float s_diag = prev[j - 1] + match_score(seq[j - 1], pat[i - 1], qual[j - 1], lp_m, lp_s);
            float s_up   = prev[j] + lp_d;
            float s_left = curr[j - 1] + ins_score(qual[j - 1], lp_i);
            float best = s_diag;
            if (s_up > best) best = s_up;
            if (s_left > best) best = s_left;
            curr[j] = best;
        }
        memcpy(prev, curr, (L + 1) * sizeof(float));
    }
    memcpy(out_scores, prev, (L + 1) * sizeof(float));
}

/* Score UMI observation (seq[0..L-1], qual[0..L-1]) against a candidate 9-bp UMI pat[0..8]. */
float score_umi_vs_cand(const uint8_t *seq, const int *qual, int L, const uint8_t *pat) {
    const float lp_m = logf(0.955f / 15.0f);
    const float lp_s = logf(0.030f / 36.0f);
    const float lp_i = logf(0.015f / 44.0f);
    const float lp_d = logf(0.015f);

    float prev[24], curr[24];
    prev[0] = 0.0f;
    for (int j = 1; j <= L; ++j) {
        prev[j] = prev[j - 1] + ins_score(qual[j - 1], lp_i);
    }
    for (int i = 1; i <= 9; ++i) {
        curr[0] = prev[0] + lp_d;
        for (int j = 1; j <= L; ++j) {
            float s_diag = prev[j - 1] + match_score(seq[j - 1], pat[i - 1], qual[j - 1], lp_m, lp_s);
            float s_up   = prev[j] + lp_d;
            float s_left = curr[j - 1] + ins_score(qual[j - 1], lp_i);
            float best = s_diag;
            if (s_up > best) best = s_up;
            if (s_left > best) best = s_left;
            curr[j] = best;
        }
        memcpy(prev, curr, (L + 1) * sizeof(float));
    }
    return prev[L];
}

/* Pairwise quality-aware UMI log-odds between two observed UMIs (s1, q1, L1) and (s2, q2, L2).
   Positive means likely same latent UMI; negative means likely different. */
float pair_umi_logodds(const uint8_t *s1, const int *q1, int L1,
                       const uint8_t *s2, const int *q2, int L2) {
    float dp[24][24];
    dp[0][0] = 0.0f;
    for (int i = 1; i <= L1; ++i) {
        dp[i][0] = dp[i - 1][0] + (q1[i - 1] <= 15 ? -3.4f : -5.0f);
    }
    for (int j = 1; j <= L2; ++j) {
        dp[0][j] = dp[0][j - 1] + (q2[j - 1] <= 15 ? -3.4f : -5.0f);
    }
    for (int i = 1; i <= L1; ++i) {
        int qi = q1[i - 1];
        uint8_t ci = s1[i - 1];
        for (int j = 1; j <= L2; ++j) {
            int qj = q2[j - 1];
            uint8_t cj = s2[j - 1];
            float diag;
            if (ci == cj) {
                if (qi >= 9 && qj >= 9) {
                    diag = 1.32f; /* ~log(4) match evidence */
                } else {
                    diag = -1.0f; /* at least one base is guaranteed error! */
                }
            } else {
                if (qi >= 17 && qj >= 17) {
                    diag = -14.0f; /* both guaranteed correct -> cannot be same base! */
                } else if (qi <= 8 || qj <= 8) {
                    diag = -1.2f; /* one is known error */
                } else if (qi >= 17 || qj >= 17) {
                    diag = -3.3f; /* one guaranteed correct, other possibly sub */
                } else {
                    diag = -2.8f; /* both could be sub */
                }
            }
            float up   = dp[i - 1][j] + (qi <= 15 ? -3.4f : -5.0f);
            float left = dp[i][j - 1] + (qj <= 15 ? -3.4f : -5.0f);
            float best = dp[i - 1][j - 1] + diag;
            if (up > best) best = up;
            if (left > best) best = left;
            dp[i][j] = best;
        }
    }
    return dp[L1][L2];
}
