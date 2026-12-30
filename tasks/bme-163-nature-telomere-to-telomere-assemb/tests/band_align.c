#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Exact banded Levenshtein global alignment (unit cost: match=0, sub=1, ins=1, del=1).
 *
 * Returns 0 on success, -1 if bandwidth is insufficient to cover (n - m),
 * -2 on allocation failure.
 *
 * Outputs:
 *   out_stats[0] = edit_distance
 *   out_stats[1] = mismatches
 *   out_stats[2] = insertions (bases in query not in ref)
 *   out_stats[3] = deletions  (bases in ref not in query)
 *
 * Also fills ref_qstart[0..n] and ref_qend[0..n] (length n+1) if non-NULL:
 *   For any reference interval [a, b) with 0 <= a < b <= n:
 *     - aligned query bases covering ref positions [a, b) and strictly interior
 *       insertions (between a and b-1) span query[ref_qstart[a] .. ref_qend[b-1]].
 *   Specifically:
 *     - ref_qstart[i] = first query index aligned to ref[i] (or next query index if ref[i] is deleted)
 *     - ref_qend[i]   = one-past-last query index aligned to ref[i] (before insertions after ref[i])
 *   Wait: what if ref[i] is deleted? Then ref_qstart[i] == ref_qend[i] == cur_q.
 *   What if there is an insertion strictly between ref[i] and ref[i+1]?
 *     ref_qend[i] is BEFORE that insertion, and ref_qstart[i+1] is AFTER that insertion.
 *     So query[ref_qstart[a] .. ref_qend[b-1]] includes:
 *       - all matches/mismatches at ref[a .. b-1]
 *       - all insertions strictly between ref[a] and ref[b-1]
 *       - NO insertions before ref[a] and NO insertions after ref[b-1]!
 */
int banded_levenshtein(
    const uint8_t *ref,
    int32_t n,
    const uint8_t *qry,
    int32_t m,
    int32_t band,
    int32_t *out_stats,
    int32_t *ref_qstart,
    int32_t *ref_qend
) {
    int32_t diff = n - m;
    if (diff < 0) diff = -diff;
    if (band < diff + 4) {
        return -1;
    }

    const int32_t width = 2 * band + 1;
    const int32_t INF = 1000000000;

    int32_t *prev = (int32_t *)malloc((size_t)width * sizeof(int32_t));
    int32_t *curr = (int32_t *)malloc((size_t)width * sizeof(int32_t));
    /* Backtrace codes: 0 = diag (match/sub), 1 = up (del from ref), 2 = left (ins in qry) */
    uint8_t *bt = (uint8_t *)malloc((size_t)(n + 1) * (size_t)width * sizeof(uint8_t));
    if (!prev || !curr || !bt) {
        free(prev);
        free(curr);
        free(bt);
        return -2;
    }

    for (int32_t k = 0; k < width; ++k) {
        prev[k] = INF;
    }
    /* Row i = 0: j goes from 0 to min(m, band) */
    int32_t j_max0 = m < band ? m : band;
    for (int32_t j = 0; j <= j_max0; ++j) {
        int32_t k = j + band; /* j - 0 + band */
        prev[k] = j;
        bt[k] = 2; /* left */
    }
    bt[band] = 0;

    for (int32_t i = 1; i <= n; ++i) {
        int32_t j_lo = i - band;
        if (j_lo < 0) j_lo = 0;
        int32_t j_hi = i + band;
        if (j_hi > m) j_hi = m;

        for (int32_t k = 0; k < width; ++k) {
            curr[k] = INF;
        }

        uint8_t *bt_row = bt + (size_t)i * (size_t)width;
        uint8_t rc = ref[i - 1];

        for (int32_t j = j_lo; j <= j_hi; ++j) {
            int32_t k = j - i + band;
            int32_t best = INF;
            uint8_t move = 0;

            /* Diagonal: (i-1, j-1) -> same k */
            if (j > 0) {
                int32_t cost = prev[k] + (rc != qry[j - 1]);
                best = cost;
                move = 0;
            }
            /* Up (deletion in query / advance ref): (i-1, j) -> k + 1 in prev */
            if (k + 1 < width) {
                int32_t cost = prev[k + 1] + 1;
                if (cost < best) {
                    best = cost;
                    move = 1;
                }
            }
            /* Left (insertion in query / advance qry): (i, j-1) -> k - 1 in curr */
            if (j > j_lo && k > 0) {
                int32_t cost = curr[k - 1] + 1;
                if (cost < best) {
                    best = cost;
                    move = 2;
                }
            }
            curr[k] = best;
            bt_row[k] = move;
        }

        int32_t *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    int32_t final_k = m - n + band;
    int32_t edit_dist = prev[final_k];
    if (edit_dist >= INF / 2) {
        free(prev);
        free(curr);
        free(bt);
        return -1;
    }

    /* Backtrack from (n, m) to (0, 0) */
    int32_t i = n;
    int32_t j = m;
    int32_t mismatches = 0;
    int32_t insertions = 0;
    int32_t deletions = 0;

    while (i > 0 || j > 0) {
        int32_t k = j - i + band;
        uint8_t move = bt[(size_t)i * (size_t)width + (size_t)k];
        if (move == 0) {
            if (ref[i - 1] != qry[j - 1]) {
                mismatches++;
            }
            if (ref_qstart && ref_qend) {
                ref_qstart[i - 1] = j - 1;
                ref_qend[i - 1] = j;
            }
            i--;
            j--;
        } else if (move == 1) {
            deletions++;
            if (ref_qstart && ref_qend) {
                ref_qstart[i - 1] = j;
                ref_qend[i - 1] = j;
            }
            i--;
        } else {
            insertions++;
            j--;
        }
    }

    out_stats[0] = edit_dist;
    out_stats[1] = mismatches;
    out_stats[2] = insertions;
    out_stats[3] = deletions;

    free(prev);
    free(curr);
    free(bt);
    return 0;
}
