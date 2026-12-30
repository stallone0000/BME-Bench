cp panel_search.cpp /tmp/panel_search_v1.cpp
cp panel_search.so /tmp/panel_search_v1.so
python3 - <<'PY'
from pathlib import Path
p=Path('panel_search.cpp')
s=p.read_text().replace('int propose(int* cycle)', 'int propose_cycle(int* cycle)')
a=s.index('    float change(')
s=s[:a]+'''    int propose(int* edges) {
        const int count = propose_cycle(edges);
        if (count == 0 || rng.index(100) >= 16) {
            return count;
        }
        const int extra = propose_cycle(edges + count);
        for (int i = 0; i < count; ++i) {
            for (int j = count; j < count + extra; ++j) {
                if (edges[i] == edges[j]) {
                    return count;
                }
            }
        }
        return count + extra;
    }

'''+s[a:]
s=s.replace('pass < 18', 'pass < 105').replace('steps = 12500','steps = 23000')
s=s.replace('int cycle[4];','int cycle[8];')
p.write_text(s)
PY
g++ -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 /tmp/check_panel.py audit random
