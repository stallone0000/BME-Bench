cp panel_search.cpp /tmp/panel_search_v2.cpp
cp panel_search.so /tmp/panel_search_v2.so
python3 - <<'PY'
from pathlib import Path
p=Path('panel_search.cpp')
s=p.read_text()
a=s.index('    void apply(')
s=s[:a]+'''    struct Move {
        std::array<int, 12> edges;
        int count;
        float delta;
    };

    void add_move(std::vector<Move>& moves, Move move) const {
        std::sort(move.edges.begin(), move.edges.begin() + move.count);
        move.delta = change(move.edges.data(), move.count);
        moves.push_back(move);
    }

    static void keep_best(std::vector<Move>& moves, size_t limit) {
        const auto less = [](const Move& a, const Move& b) {
            if (a.delta != b.delta) {
                return a.delta < b.delta;
            }
            return a.edges < b.edges;
        };
        std::sort(moves.begin(), moves.end(), less);
        moves.erase(std::unique(moves.begin(), moves.end(), [](const Move& a, const Move& b) {
            return a.count == b.count && a.edges == b.edges;
        }), moves.end());
        if (moves.size() > limit) {
            moves.resize(limit);
        }
    }

    Move combine(const Move& a, const Move& b) const {
        Move combined{};
        combined.delta = a.delta + b.delta;
        for (int i = 0; i < a.count; ++i) {
            const int edge = a.edges[i];
            const float* row = gram_row(edge);
            for (int j = 0; j < b.count; ++j) {
                const int other = b.edges[j];
                if (other == edge) {
                    return {};
                }
                combined.delta += 2 * sign[edge] * sign[other] * row[other];
            }
        }
        combined.count = a.count + b.count;
        std::merge(a.edges.begin(), a.edges.begin() + a.count,
                   b.edges.begin(), b.edges.begin() + b.count, combined.edges.begin());
        return combined;
    }

    bool polish() {
        // Search joint reversals whose interaction can make them profitable
        // even when each component alone would increase the score.
        std::vector<Move> atomic, joined;
        for (int a = 0; a < patterns; ++a) {
            for (int edge : directed[a][a]) {
                add_move(atomic, {{edge}, 1, 0});
            }
            for (int b = 0; b < a; ++b) {
                for (int left : directed[a][b]) {
                    for (int right : directed[b][a]) {
                        add_move(atomic, {{left, right}, 2, 0});
                    }
                }
            }
        }
        for (int i = 0; i < 900; ++i) {
            Move move{};
            move.count = propose_cycle(move.edges.data());
            if (move.count > 2) {
                add_move(atomic, move);
            }
        }
        keep_best(atomic, 100);
        Move best_move{};
        best_move.delta = -0.000001f;
        for (size_t i = 0; i < atomic.size(); ++i) {
            const Move& first = atomic[i];
            if (first.delta < best_move.delta) {
                best_move = first;
            }
            for (size_t j = 0; j < i; ++j) {
                const Move pair = combine(first, atomic[j]);
                if (pair.count != 0) {
                    if (pair.delta < best_move.delta) {
                        best_move = pair;
                    }
                    joined.push_back(pair);
                }
            }
        }
        keep_best(joined, 54);
        for (const Move& pair : joined) {
            for (const Move& first : atomic) {
                const Move triple = combine(pair, first);
                if (triple.count != 0 && triple.delta < best_move.delta) {
                    best_move = triple;
                }
            }
        }
        if (best_move.count == 0) {
            return false;
        }
        apply(best_move.edges.data(), best_move.count);
        return true;
    }

'''+s[a:]
s=s.replace('pass < 105', 'pass < 85')
a=s.index('\n        }\n\n        for (int i = 0; i < size; ++i) {\n            result')
s=s[:a]+'''
            for (int i = 0; i < 5 && !done && polish(); ++i) {
                block_scores_cache = block_scores();
                done = record();
            }
'''+s[a:]
p.write_text(s)
PY
g++ -O3 -std=c++17 -fPIC -shared panel_search.cpp -o panel_search.so
python3 /tmp/check_panel.py audit random
