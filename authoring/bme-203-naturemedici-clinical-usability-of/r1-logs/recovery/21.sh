cp /tmp/panel_search_v4.cpp panel_search.cpp
python3 - <<'PY'
from pathlib import Path
p = Path('panel_search.cpp')
s = p.read_text()
a=s.index('    int propose_cycle(')
s=s[:a]+'''    int close_cycle(int current, int start, unsigned visited, int* path) {
        const int offset = rng.index(patterns);
        for (int i = 0; i < patterns; ++i) {
            const int next = (offset + i) % patterns;
            if (directed[current][next].empty()) {
                continue;
            }
            if (next == start) {
                path[0] = sample(current, next);
                return 1;
            }
            if (visited & (1U << next)) {
                continue;
            }
            const int count = close_cycle(next, start, visited | (1U << next), path + 1);
            if (count != 0) {
                path[0] = sample(current, next);
                return 1 + count;
            }
        }
        return 0;
    }

'''+s[a:]
s=s.replace('        const int choice = rng.index(100);','''        const int choice = rng.index(200);
        if (choice >= 195) {
            const int path = close_cycle(b, a, (1U << a) | (1U << b), cycle + 1);
            return path == 0 ? 0 : 1 + path;
        }''')
s=s.replace('choice < 73','choice < 142').replace('choice < 94','choice < 185')
s=s.replace('std::array<int, 12> edges;', 'std::array<int, 3 * patterns> edges;')
s=s.replace('int cycle[8];','int cycle[2 * patterns];')
a=s.index('public:\n    Search')
s=s[:a]+'''    void enumerate_small() {
        // Keep the first sign fixed because swapping the two arms leaves all
        // scores and feasibility unchanged. Gray-code order flips one edge.
        std::array<int, patterns> excess{};
        for (unsigned step = 1; step < (1U << (size - 1)); ++step) {
            const int edge = 1 + __builtin_ctz(step);
            const int a = tail(edge);
            const int b = head(edge);
            --excess[a];
            ++excess[b];
            reverse(edge);
            if (std::all_of(excess.begin(), excess.end(), [](int value) { return value == 0; })) {
                record();
            }
        }
    }

'''+s[a:]
s=s.replace('    void run(int64_t* result) {\n        initialize();\n        bool done = record();', '    void anneal() {\n        bool done = false;')
a=s.index('        for (int i = 0; i < size; ++i) {\n            result')
s=s[:a]+'''    }

    void run(int64_t* result) {
        initialize();
        const bool meets_goal = record();
        if (size <= 16) {
            enumerate_small();
        } else if (!meets_goal) {
            anneal();
        }
'''+s[a:]
# Keep the public API limited to construction and the run entry point.
a=s.index('public:\n    Search')
b=s.index('    void anneal()',a)
constructor=s[a:b]
s=s[:a]+s[b:]
a=s.index('    void run(int64_t* result)')
s=s[:a]+constructor+s[a:]
s=s.replace('            }\n\n        }\n\n    }','            }\n        }\n    }')
p.write_text(s)
PY
g++ -Wall -Wextra -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 smoke.py
sed -e 's/\[1,.2,.03,.06,.1,.01,.02,.001\]/[1,.2,.08,.12,.14,.05,.06,.045]/' -e 's/781+i/9231+i/' -e 's/range(18)/range(36)/' /tmp/check_panel.py >/tmp/check_balanced_panel.py
python3 /tmp/check_balanced_panel.py audit
