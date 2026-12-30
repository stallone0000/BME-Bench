// Independent exact global Levenshtein distance (unit sub/ins/del, zero match, no end discount).
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int exact_levenshtein(const uint8_t* a, int n, const uint8_t* b, int m) {
    if (n <= 0) return m > 0 ? m : 0;
    if (m <= 0) return n;
    // Ensure inner loop runs over shorter string for cache locality
    if (n < m) {
        std::swap(a, b);
        std::swap(n, m);
    }
    std::vector<int> prev(m + 1), cur(m + 1);
    for (int j = 0; j <= m; ++j) prev[j] = j;
    for (int i = 1; i <= n; ++i) {
        cur[0] = i;
        const uint8_t ai = a[i - 1];
        for (int j = 1; j <= m; ++j) {
            const int del_cost = prev[j] + 1;
            const int ins_cost = cur[j - 1] + 1;
            const int sub_cost = prev[j - 1] + (ai == b[j - 1] ? 0 : 1);
            cur[j] = std::min(std::min(del_cost, ins_cost), sub_cost);
        }
        prev.swap(cur);
    }
    return prev[m];
}
