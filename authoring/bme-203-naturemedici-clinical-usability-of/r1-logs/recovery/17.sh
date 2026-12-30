cp panel_search.cpp /tmp/panel_search_v4.cpp
cp panel_search.so /tmp/panel_search_v4.so
python3 - <<'PY'
from pathlib import Path
p=Path('panel_search.cpp')
s=p.read_text()
a=s.index('    void apply(')
s=s[:a]+'''    void anneal_stage(float temperature, float balance_penalty, int steps, bool& done) {
        // Balance can be relaxed during exploratory stages. Only exactly
        // balanced orientations are considered for the result or polishing.
        std::array<int, patterns> excess{};
        int imbalance = 0;
        for (int i = 0; i < size; ++i) {
            excess[tail(i)] += 1;
            excess[head(i)] -= 1;
        }
        for (int& value : excess) {
            value /= 2;
            imbalance += value * value;
        }
        std::array<float, 513> probability;
        for (size_t k = 0; k < probability.size(); ++k) {
            probability[k] = std::exp(-float(k) / 32);
        }
        float change_since_check = 0;
        for (int step = 0; step < steps; ++step) {
            int cycle[8];
            const bool independent = balance_penalty > 0 && rng.index(100) < 58;
            int count;
            int a = 0;
            int b = 0;
            int balance_change = 0;
            if (independent) {
                count = 1;
                cycle[0] = rng.index(size);
                a = tail(cycle[0]);
                b = head(cycle[0]);
                if (a != b) {
                    balance_change = 2 * (1 - excess[a] + excess[b]);
                }
            } else {
                count = propose(cycle);
                if (count == 0) {
                    continue;
                }
            }
            const float delta = change(cycle, count) + balance_penalty * balance_change;
            const float scaled = delta * (32 / temperature);
            if (delta > 0 && (scaled >= 512 || rng.unit() >= probability[int(scaled)])) {
                continue;
            }
            apply(cycle, count);
            if (independent) {
                --excess[a];
                ++excess[b];
                imbalance += balance_change;
            }
            change_since_check += delta;
            if (imbalance == 0 &&
                (change_since_check < -0.012f || delta < -0.002f)) {
                done = record();
                change_since_check = 0;
                if (done) {
                    return;
                }
            }
        }
        if (imbalance == 0) {
            done = record();
        }
        reset_field();
    }

'''+s[a:]
a=s.index('                // Tabulate probabilities')
b=s.index('            for (int i = 0; i < 6',a)
s=s[:a]+'''                const bool relaxed = pass % 5 == 1 || pass % 5 == 4;
                const float penalty = !relaxed ? 0.0f : (stage < 10 ? 0.006f : 0.045f);
                anneal_stage(temperature, penalty, steps, done);
            }
            if (pass % 5 == 1 || pass % 5 == 4) {
                restore(best);
                reset_field();
            }
'''+s[b:]
p.write_text(s)
PY
g++ -Wall -Wextra -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 /tmp/check_panel.py audit random
