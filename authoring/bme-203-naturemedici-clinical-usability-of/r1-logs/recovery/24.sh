python3 - <<'PY'
from pathlib import Path
p=Path('panel_search.cpp')
s=p.read_text()
s=s.replace('constexpr int block_width = 12;', '''constexpr int block_width = 12;
constexpr std::array<double, 4> limits = {0.0145, 0.01595, 0.0152, 0.0144};
constexpr double stopping_mean = 0.65;''')
s=s.replace('        constexpr std::array<double, 4> target = {0.0145, 0.01595, 0.0152, 0.0144};\n','')
s=s.replace('scores[j] / target[j]', 'scores[j] / limits[j]')
s=s.replace('return mean < 0.65 && highest < 0.90;', 'return mean < stopping_mean && highest < 0.90;')
a=s.index('    void anneal()')
s=s[:a]+'''    double energy() const {
        double value = 0;
        for (int i = 0; i < size; ++i) {
            value += sign[i] * field[i];
        }
        return value;
    }

    double recording_ceiling(float mixing) const {
        // A bound from the current metric on the unweighted mean of the four
        // relative block scores. Above it, no saved solution can improve.
        double largest_weight = 0;
        for (int j = 0; j < 4; ++j) {
            largest_weight = std::max(largest_weight, weights[j] * limits[j]);
        }
        const double saved = *std::max_element(specialist_quality.begin(),
                                               specialist_quality.end());
        const double ceiling = std::max({stopping_mean, best_quality, 1.5 * saved});
        return (1 - mixing) * columns * largest_weight * ceiling + 0.002;
    }

'''+s[a:]
s=s.replace('        constexpr int steps = 23000;','''        constexpr int steps = 23000;
        // Tabulate acceptance probabilities in bins of change / temperature.
        std::array<float, 513> probability;
        for (size_t k = 0; k < probability.size(); ++k) {
            probability[k] = std::exp(-float(k) / 32);
        }''')
s=s.replace('            const float mixing = pass', '            float mixing = pass')
s=s.replace('                    rebuild(0.0f);','                    mixing = 0.0f;\n                    rebuild(mixing);')
s=s.replace('''                // Tabulate probabilities in bins of delta / temperature.
                std::array<float, 513> probability;
                for (size_t k = 0; k < probability.size(); ++k) {
                    probability[k] = std::exp(-float(k) / 32);
                }
                float change_since_check = 0;''','''                float change_since_check = 0;
                double current_energy = energy();
                double ceiling = recording_ceiling(mixing);''')
s=s.replace('''                        change_since_check += delta;
                        if (change_since_check < -0.012f || (stage > 6 && delta < -0.002f)) {
                            done = record();
                            change_since_check = 0;''','''                        current_energy += 4 * delta;
                        change_since_check += delta;
                        if (current_energy <= ceiling &&
                            (change_since_check < -0.012f || (stage > 6 && delta < -0.002f))) {
                            done = record();
                            ceiling = recording_ceiling(mixing);
                            change_since_check = 0;''')
# The exploration term is nonnegative, so it can only increase the ceiling
# for candidates. Gate only under the diagonal objective.
s=s.replace('double recording_ceiling(float mixing) const', 'double recording_ceiling() const')
s=s.replace('return (1 - mixing) * columns * largest_weight * ceiling + 0.002;', 'return columns * largest_weight * ceiling + 0.002;')
s=s.replace('double ceiling = recording_ceiling(mixing);', 'double ceiling = recording_ceiling();')
s=s.replace('if (current_energy <= ceiling &&', 'if ((mixing > 0 || current_energy <= ceiling) &&')
s=s.replace('ceiling = recording_ceiling(mixing);','ceiling = recording_ceiling();')
p.write_text(s)
PY
g++ -Wall -Wextra -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 smoke.py
python3 /tmp/reference_panel.py
