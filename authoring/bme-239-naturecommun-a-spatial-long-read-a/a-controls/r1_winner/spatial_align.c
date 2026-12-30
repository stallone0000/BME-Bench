#include <math.h>
#include <string.h>

#define WIDTH 76
#define NEG (-10000.0f)

static inline float max2(float x, float y) { return x > y ? x : y; }

static void emissions(const char *seq, const unsigned char *q,
                      float emit[4][WIDTH], float *ins) {
    const char *bases = "ACGT";
    for (int j = 0; j < WIDTH; ++j) {
        ins[j] = q[j] <= 8 ? -0.8f : (q[j] <= 15 ? -2.75f : -8.5f);
        for (int k = 0; k < 4; ++k) {
            if (seq[j] == bases[k])
                emit[k][j] = q[j] <= 8 ? -6.5f : 1.29f;
            else
                emit[k][j] = q[j] <= 8 ? -0.85f : (q[j] <= 16 ? -1.85f : -8.5f);
        }
    }
}

static inline int base(char c) {
    return c == 'A' ? 0 : c == 'C' ? 1 : c == 'G' ? 2 : 3;
}

/* Coordinate j is a boundary before observed base j. */
static void forward(float *row, const char *ref, int n, int left, int right,
                    int clipped, float emit[4][WIDTH], const float *ins) {
    for (int i = 0; i < n; ++i) {
        float *match = emit[base(ref[i])];
        float diagonal = row[left];
        row[left] = left == 0 && clipped ? 0 : diagonal - 3.45f;
        for (int j = left + 1; j <= right; ++j) {
            float previous = row[j];
            row[j] = max2(diagonal + match[j-1],
                          max2(previous - 3.45f, row[j-1] + ins[j-1]));
            diagonal = previous;
        }
    }
}

void spatial_profile(const char *seq, const unsigned char *q, const char *tags,
                     int count, float *profiles, float *tail, float *generic,
                     float *anchor_quality) {
    const char *primer = "TACACGACGCTCTTCCGATCT";
    const char *linker = "TCTTCAGCGTTCCCGAGA";
    float emit[4][WIDTH], ins[WIDTH], primer_row[WIDTH], row[WIDTH];
    float link[42][WIDTH];
    emissions(seq, q, emit, ins);

    float prefix[120];
    prefix[0] = 0;
    for (int j = 0; j < 119; ++j) {
        float value = seq[j] == 'T' ? 1.17f : (q[j] > 16 ? -2.25f : -1.25f);
        prefix[j+1] = prefix[j] + value;
    }
    float best_tail = NEG;
    for (int j = 0; j < WIDTH; ++j) {
        float best = NEG;
        for (int len = 19; len <= 42; ++len) {
            float difference = len - 30;
            float value = prefix[j+len] - prefix[j] - 0.83f * len
                          - 0.049f * difference * difference;
            best = max2(best, value);
        }
        tail[j] = best;
        best_tail = max2(best_tail, best);
    }

    float best_link = NEG;
    for (int start = 0; start < 42; ++start) {
        int end = start + 25;
        row[start] = 0;
        for (int j = start + 1; j <= end; ++j)
            row[j] = row[j-1] + ins[j-1];
        forward(row, linker, 18, start, end, 0, emit, ins);
        for (int j = start + 11; j <= end; ++j) {
            link[start][j] = row[j];
            best_link = max2(best_link, row[j]);
        }
    }
    *anchor_quality = best_link + best_tail;
    int starts[630], ends[630], pairs = 0;
    int low = WIDTH - 1, high = 0;
    for (int start = 0; start < 42; ++start) {
        for (int j = start + 11; j <= start + 25; ++j) {
            if (link[start][j] >= best_link - 14) {
                starts[pairs] = start;
                ends[pairs++] = j;
                if (j < low) low = j;
                if (j > high) high = j;
            }
        }
    }
    high = high + 17 < WIDTH ? high + 17 : WIDTH - 1;

    primer_row[0] = 0;
    for (int j = 1; j < 42; ++j)
        primer_row[j] = primer_row[j-1] + ins[j-1];
    forward(primer_row, primer, 20, 0, 41, 1, emit, ins);

    for (int k = 0; k < count; ++k) {
        const char *tag = tags + 14 * k;
        float *out = profiles + WIDTH * k;
        memcpy(row, primer_row, 42 * sizeof(float));
        forward(row, tag, 8, 0, 41, 1, emit, ins);
        for (int j = 0; j < WIDTH; ++j)
            out[j] = NEG;
        for (int pair = 0; pair < pairs; ++pair) {
            int start = starts[pair], j = ends[pair];
            out[j] = max2(out[j], row[start] + link[start][j]);
        }
        forward(out, tag + 8, 6, low, high, 0, emit, ins);
    }
    /* The unknown UMI is integrated approximately with a best-base path.
       Its final two reference positions exclude T. */
    memcpy(generic, tail, WIDTH * sizeof(float));
    for (int i = 8; i >= 0; --i) {
        float diagonal = generic[WIDTH-1];
        generic[WIDTH-1] -= 3.45f;
        for (int j = WIDTH-2; j >= 0; --j) {
            float previous = generic[j];
            float match = max2(emit[0][j], max2(emit[1][j], emit[2][j]));
            if (i < 7) match = max2(match, emit[3][j]);
            generic[j] = max2(diagonal + match,
                              max2(previous - 3.45f, generic[j+1] + ins[j]));
            diagonal = previous;
        }
    }
}

void spatial_score(const char *seq, const unsigned char *q, const float *profiles,
                   const float *tail, const char *umis, const int *tags,
                   int count, int low, int high, float *scores) {
    float emit[4][WIDTH], ins[WIDTH];
    float cache[128][WIDTH];
    unsigned int saved[128] = {0};
    emissions(seq, q, emit, ins);
    for (int k = 0; k < count; ++k) {
        const float *profile = profiles + WIDTH * tags[k];
        const char *umi = umis + 9 * k;
        unsigned int key = 1;
        for (int i = 0; i < 9; ++i)
            key = (key << 2) | base(umi[i]);
        unsigned int slot = (key * 2654435761u) >> 25;
        float *row = cache[slot];
        if (saved[slot] != key) {
            saved[slot] = key;
            memcpy(row + low, tail + low, (high - low + 1) * sizeof(float));
            for (int i = 8; i >= 0; --i) {
                float *match = emit[base(umi[i])];
                float diagonal = row[high];
                row[high] -= 3.45f;
                for (int j = high-1; j >= low; --j) {
                    float previous = row[j];
                    row[j] = max2(diagonal + match[j],
                                  max2(previous - 3.45f, row[j+1] + ins[j]));
                    diagonal = previous;
                }
            }
        }
        float best = NEG;
        for (int j = low; j <= high - 4; ++j)
            best = max2(best, row[j] + profile[j]);
        scores[k] = best;
    }
}
