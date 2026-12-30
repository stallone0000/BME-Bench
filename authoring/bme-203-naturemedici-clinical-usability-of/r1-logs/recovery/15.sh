cp panel_search.cpp /tmp/panel_search_v3.cpp
cp panel_search.so /tmp/panel_search_v3.so
cp panel_allocation.py /tmp/panel_allocation_v3.py
python3 - <<'PY'
from pathlib import Path
p=Path('panel_allocation.py')
s=p.read_text().replace('[ctypes.c_void_p] * 3','[ctypes.c_void_p] * 4')
s=s.replace('    result = torch.empty', '''    # A regularized covariance metric helps exploratory moves along correlated
    # audit columns. Final comparisons use the contract's diagonal metric.
    eigenvalues, directions = torch.linalg.eigh(normalized.T @ normalized)
    exploration = ((normalized @ directions)
                   * (eigenvalues.clamp_min(0) + 0.35).pow(-0.25)).contiguous()
    result = torch.empty''')
s=s.replace('_solve(len(pairs), normalized.data_ptr(), codes.contiguous().data_ptr(), result.data_ptr())','codes = codes.contiguous()\n    _solve(len(pairs), normalized.data_ptr(), exploration.data_ptr(), codes.data_ptr(),\n           result.data_ptr())')
p.write_text(s)
p=Path('panel_search.cpp')
s=p.read_text()
s=s.replace('    const double* rows;', '    const double* rows;\n    const double* exploration_rows;')
s=s.replace('    std::vector<int> sign, position, best;', '    std::vector<int> sign, position, best;\n    std::array<std::vector<int>, 4> specialists;\n    std::array<double, 4> specialist_quality = {1e100, 1e100, 1e100, 1e100};')
s=s.replace('    std::vector<float> gram, field;', '    std::vector<float> gram, field, exploration_gram;\n    std::array<std::vector<float>, 4> block_gram;')
a=s.index('    void rebuild()')
b=s.index('    void reset_field()',a)
s=s[:a]+'''    void precompute_products() {
        for (auto& block : block_gram) {
            block.resize(size * size);
        }
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int block = 0; block < 4; ++block) {
                    double product = 0;
                    for (int c = block * block_width; c < (block + 1) * block_width; ++c) {
                        product += rows[i * columns + c] * rows[j * columns + c];
                    }
                    block_gram[block][i * size + j] = block_gram[block][j * size + i] = product;
                }
                double product = 0;
                for (int c = 0; c < columns; ++c) {
                    product += exploration_rows[i * columns + c] * exploration_rows[j * columns + c];
                }
                exploration_gram[i * size + j] = exploration_gram[j * size + i] = product;
            }
        }
    }

    void rebuild(float mixing) {
        for (int i = 0; i < size * size; ++i) {
            gram[i] = (1 - mixing) * (weights[0] * block_gram[0][i]
                      + weights[1] * block_gram[1][i] + weights[2] * block_gram[2][i]
                      + weights[3] * block_gram[3][i]) + mixing * exploration_gram[i];
        }
        reset_field();
    }

'''+s[b:]
s=s.replace('void restore_best() {','void restore(const std::vector<int>& orientation) {').replace('sign[i] != best[i]', 'sign[i] != orientation[i]')
s=s.replace('    bool record() {','    bool record() {\n        const auto scores = block_scores();')
s=s.replace('block_scores_cache[j] / target[j]', 'scores[j] / target[j]')
s=s.replace('        return mean < 0.68 && highest < 0.91;', '''        for (int j = 0; j < 4; ++j) {
            const double specialist = (2 * mean + scores[j] / target[j]) / 3;
            if (specialist < specialist_quality[j]) {
                specialist_quality[j] = specialist;
                specialists[j] = sign;
            }
        }
        return mean < 0.65 && highest < 0.90;''')
s=s.replace('    std::array<double, 4> block_scores_cache{};\n\n','')
s=s.replace('Search(int n, const double* values, const int64_t* codes)\n        : size(n), rows(values), masks(codes), sign(n), position(n), best(n),\n          gram(n * n), field(n) {}','Search(int n, const double* values, const double* exploratory, const int64_t* codes)\n        : size(n), rows(values), exploration_rows(exploratory), masks(codes),\n          sign(n), position(n), best(n), gram(n * n), field(n), exploration_gram(n * n) {}')
s=s.replace('        block_scores_cache = block_scores();\n        bool done = record();','        bool done = record();\n        precompute_products();')
s=s.replace('pass < 85','pass < 120')
s=s.replace('            restore_best();','''            if (pass % 3 == 2) {
                restore(specialists[(pass / 3) % 4]);
            } else {
                restore(best);
            }''')
s=s.replace('            block_scores_cache = block_scores();','            const auto start_scores = block_scores();',1)
s=s.replace('block_scores_cache[j] * base[j]','start_scores[j] * base[j]')
s=s.replace('            rebuild();\n            const float peak = pass == 0 ? 0.115f : (pass % 4 == 0 ? 0.050f : 0.027f);','''            const float mixing = pass % 5 < 2 ? 0.0f : (pass % 5 == 2 ? 0.45f : 0.8f);
            rebuild(mixing);
            const float peak = pass % 17 == 0 ? 0.15f : (pass % 4 == 0 ? 0.056f : 0.027f);''')
s=s.replace('                const float temperature =','''                if (stage == 11 && mixing != 0) {
                    rebuild(0.0f);
                }
                const float temperature =''')
s=s.replace('                            block_scores_cache = block_scores();\n','').replace('                block_scores_cache = block_scores();\n','')
s=s.replace('            for (int i = 0; i < 5 && !done && polish(); ++i) {\n                done = record();','            for (int i = 0; i < 6 && !done && polish(); ++i) {\n                done = record();')
s=s.replace('const double* rows, const int64_t* masks,\n                             int64_t* result) {\n    Search(size, rows, masks)', 'const double* rows, const double* exploration,\n                             const int64_t* masks, int64_t* result) {\n    Search(size, rows, exploration, masks)')
p.write_text(s)
PY
g++ -Wall -Wextra -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 /tmp/check_panel.py audit random
