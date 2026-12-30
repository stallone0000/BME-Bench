// Modified extract: fixed layout and causal streaming panel planning interface. Apache-2.0.
template<int blocksize_, int groupsize_, int numItems_>
struct AlignmentThreadLayout{
    static constexpr int blocksize = blocksize_;
    static constexpr int groupsize = groupsize_;
    static constexpr int numItems = numItems_;
    static constexpr int tileSize = groupsize * numItems;
    static constexpr int groupsPerBlock = blocksize / groupsize;
};

template<int blocksize_, int groupsize_, int numItems_>
struct PairHMMKernelConfig{
    using AlignmentThreadLayout = AlignmentThreadLayout<blocksize_, groupsize_, numItems_>;

    static constexpr int blocksize = AlignmentThreadLayout::blocksize;
    static constexpr int groupsize = AlignmentThreadLayout::groupsize;
    static constexpr int numItems = AlignmentThreadLayout::numItems;
    static constexpr int tileSize = AlignmentThreadLayout::tileSize;
    static constexpr int groupsPerBlock = AlignmentThreadLayout::groupsPerBlock;
};

using Layout = PairHMMKernelConfig<32,32,4>;

// BEGIN EDIT
class StreamPlanner {
    static constexpr int max_candidates = 160;

    // The two tries give stable identities to exact prefixes and reversed suffixes.
    struct Node {
        int child[5]{};
        int epoch = 0, local = -1;
        unsigned seen = 0;
        bool resident = false;
    };
    struct Key {
        int node, length, side;
        bool hit;
        int head = -1, support = 0;
        double discount = 0.0;
    };
    struct Option {
        int key[2]{-1, -1};
        int link[2]{-1, -1};
        int skew = 0;
    };
    struct Row {
        const std::string* seq;
        int multiplicity = 1;
        std::vector<Option> options;
    };
    struct Stats {
        int work[2]{}, count[2]{}, skew = 0, idle[2]{};
        double discount = 0.0;
    };
    using Move = std::pair<int, int>;
    using Histogram = std::array<int, MAXH>;

    struct IdleCost {
        int rank[MAXH]{};
        int values[max_candidates]{};
        // Window sums for each possible block-start position modulo four.
        int prefix[max_candidates + 1][4]{};
        int size = 0, sum = 0, idle = 0;

        void build(const Histogram& hist) {
            size = 0;
            sum = 0;
            for (int len = MAXH - 1; len >= 1; --len) {
                rank[len] = size;
                for (int k = 0; k < hist[len]; ++k) {
                    values[size] = len;
                    for (int phase = 0; phase < 4; ++phase)
                        prefix[size + 1][phase] = prefix[size][phase];
                    prefix[size + 1][size & 3] += len;
                    ++size;
                    sum += len;
                }
            }
            idle = 4 * prefix[size][0] - sum;
            if (size % 4) idle -= (4 - size % 4) * values[size - size % 4];
        }

        int changed(int removed, int added) const {
            if (removed == added) return idle;
            const int erase = removed ? rank[removed] : size;
            const int insert = added ? rank[added] : size;
            const int new_size = size + bool(added) - bool(removed);
            const int tail = new_size - new_size % 4;
            int pos = 0, block_max_sum = 0, tail_max = 0;
            auto append = [&](int first, int last) {
                if (first >= last) return;
                const int phase = (first - pos + 4 * max_candidates) % 4;
                block_max_sum += prefix[last][phase] - prefix[first][phase];
                if (tail >= pos && tail - pos < last - first)
                    tail_max = values[first + tail - pos];
                pos += last - first;
            };
            auto append_without_erased = [&](int first, int last) {
                if (erase >= first && erase < last) {
                    append(first, erase);
                    append(erase + 1, last);
                } else {
                    append(first, last);
                }
            };
            append_without_erased(0, insert);
            if (added) {
                if (pos % 4 == 0) block_max_sum += added;
                if (pos == tail) tail_max = added;
                ++pos;
            }
            append_without_erased(insert, size);
            return 4 * block_max_sum - (sum + added - removed)
                   - ((4 - new_size % 4) % 4) * tail_max;
        }
    };

    struct Objective {
        double side[2], work_target[2], boundary, skew_target, idle_credit;
        double work_penalty = 0.45, skew_penalty = 1.25, idle_penalty = 2.45;
        int miss_target = 2 * max_candidates;
        double miss_penalty = 0.0;

        double idle_excess(const Stats& s) const {
            return std::max(0.0, s.idle[0] + s.idle[1]
                            - 0.018 * (s.work[0] + s.work[1]) - idle_credit);
        }

        double operator()(const Stats& s) const {
            const int misses = s.count[0] + s.count[1];
            return side[0] * s.work[0] + side[1] * s.work[1] - s.discount
                 + work_penalty * (std::max(0.0, s.work[0] - work_target[0])
                                 + std::max(0.0, s.work[1] - work_target[1]))
                 + boundary * misses + miss_penalty * std::max(0, misses - miss_target)
                 + 0.55 * s.skew + skew_penalty * std::max(0.0, s.skew - skew_target)
                 + 0.55 * (s.idle[0] + s.idle[1]) + idle_penalty * idle_excess(s);
        }
    };

    struct Search {
        const std::vector<Row>& rows;
        const std::vector<Key>& keys;
        const Objective& objective;
        std::vector<int> cuts, uses;
        Stats stats;
        Histogram hist[2]{};

        Search(const std::vector<Row>& rows_, const std::vector<Key>& keys_,
               const Objective& goal, std::vector<int> seed)
            : rows(rows_), keys(keys_), objective(goal), cuts(std::move(seed)), uses(keys.size()) {
            for (int i = 0; i < int(rows.size()); ++i) update(i, cuts[i], 1);
            refresh_idle();
        }

        static void facility(Stats& s, const Key& key, int sign) {
            s.count[key.side] += sign;
            s.work[key.side] += sign * key.length;
            s.discount += sign * key.discount;
        }

        void update(int row, int cut, int sign) {
            const auto& choice = rows[row].options[cut];
            stats.skew += sign * rows[row].multiplicity * choice.skew;
            for (int id : choice.key) {
                const Key& key = keys[id];
                if (key.hit) continue;
                int before = uses[id];
                uses[id] += sign;
                if (!before || !uses[id]) {
                    facility(stats, key, sign);
                    hist[key.side][key.length] += sign;
                }
            }
        }

        void refresh_idle() {
            for (int side = 0; side < 2; ++side) {
                int rank = 0, max_length = 0, idle = 0;
                for (int len = MAXH - 1; len >= 1; --len) {
                    for (int k = 0; k < hist[side][len]; ++k) {
                        if (rank % 4 == 0) max_length = len;
                        idle += max_length - len;
                        ++rank;
                    }
                }
                stats.idle[side] = idle;
            }
        }

        void change(int row, int cut) {
            update(row, cuts[row], -1);
            cuts[row] = cut;
            update(row, cut, 1);
        }

        void sweep(const std::vector<int>& order, bool reverse) {
            IdleCost idle[2];
            for (int side = 0; side < 2; ++side) idle[side].build(hist[side]);
            for (int index = 0; index < int(order.size()); ++index) {
                const int row = order[reverse ? order.size() - 1 - index : index];
                const auto& r = rows[row];
                const Option& old = r.options[cuts[row]];
                int best = cuts[row];
                double best_score = objective(stats);
                Stats base = stats;
                int removed[2]{};
                for (int s = 0; s < 2; ++s) {
                    const auto& key = keys[old.key[s]];
                    if (!key.hit && uses[old.key[s]] == 1) {
                        facility(base, key, -1);
                        removed[s] = key.length;
                    }
                }
                for (int cut = 1; cut < int(r.options.size()); ++cut) {
                    if (cut == cuts[row]) continue;
                    const Option& option = r.options[cut];
                    Stats trial = base;
                    trial.skew += r.multiplicity * (option.skew - old.skew);
                    int added[2]{};
                    for (int s = 0; s < 2; ++s) {
                        const auto& key = keys[option.key[s]];
                        if (!key.hit && !uses[option.key[s]]) {
                            facility(trial, key, 1);
                            added[s] = key.length;
                        }
                    }
                    trial.idle[0] = trial.idle[1] = 0;
                    if (objective(trial) >= best_score - 1e-8) continue;
                    for (int s = 0; s < 2; ++s)
                        trial.idle[s] = idle[s].changed(removed[s], added[s]);
                    const double score = objective(trial);
                    if (score < best_score - 1e-8) {
                        best_score = score;
                        best = cut;
                    }
                }
                if (best != cuts[row]) {
                    change(row, best);
                    for (int s = 0; s < 2; ++s) {
                        idle[s].build(hist[s]);
                        stats.idle[s] = idle[s].idle;
                    }
                }
            }
        }

        bool batch(const std::vector<Move>& moves, std::vector<Move>& undo) {
            undo.clear();
            const Stats previous = stats;
            for (auto [row, cut] : moves) {
                if (cuts[row] != cut) {
                    undo.emplace_back(row, cuts[row]);
                    change(row, cut);
                }
            }
            if (undo.empty()) return false;
            const double before = objective(previous);
            stats.idle[0] = stats.idle[1] = 0;
            if (objective(stats) < before - 1e-8) {
                refresh_idle();
                if (objective(stats) < before - 1e-8) return true;
            }
            for (auto [row, cut] : undo) change(row, cut);
            stats = previous;
            return false;
        }
    };

    int cache_cap_, epoch_ = 0;
    int total_length_ = 0, candidate_count_ = 0, admissions_ = 0;
    Stats spent_;
    std::vector<Node> trie_{2};
    std::vector<std::pair<int, FragmentKey>> resident_;

    int extend(int node, char letter) {
        const int base = letter == 'A' ? 0 : letter == 'C' ? 1 :
                         letter == 'G' ? 2 : letter == 'T' ? 3 : 4;
        int next = trie_[node].child[base];
        if (!next) {
            next = int(trie_.size());
            trie_[node].child[base] = next;
            trie_.emplace_back();
        }
        return next;
    }

    static std::vector<int> seed(const std::vector<Row>& rows, const std::vector<Key>& keys,
                                 const Objective& goal, int mode) {
        std::vector<int> cuts;
        for (const auto& row : rows) {
            int best = 0;
            double cost = std::numeric_limits<double>::infinity();
            for (int c = 1; c < int(row.options.size()); ++c) {
                const Option& option = row.options[c];
                double trial = (mode == 0 ? 2.4 : mode == 1 ? 0.7 : 1.35) * option.skew;
                for (int id : option.key) {
                    const Key& key = keys[id];
                    if (key.hit) continue;
                    const double support = mode == 2 ? std::sqrt(double(key.support)) : key.support;
                    trial += (goal.side[key.side] * key.length + goal.boundary - key.discount) / support;
                }
                if (trial < cost) {
                    cost = trial;
                    best = c;
                }
            }
            cuts.push_back(best);
        }
        return cuts;
    }

    void retain(EpochPlan& result, const std::vector<Row>& rows,
                const std::vector<Key>& keys, const std::vector<int>& cuts) {
        struct Entry {
            int node, key, row, cut, uses, side, length;
            double priority;
        };
        std::vector<Entry> pool;
        std::vector<int> where(keys.size(), -1);
        for (int i = 0; i < int(rows.size()); ++i) {
            const int cut = cuts[i];
            for (int id : rows[i].options[cut].key) {
                if (where[id] < 0) {
                    where[id] = int(pool.size());
                    pool.push_back({keys[id].node, id, i, cut, 1, keys[id].side, keys[id].length, 0.0});
                } else {
                    ++pool[where[id]].uses;
                }
            }
        }
        for (const auto& item : resident_) {
            const Node& node = trie_[item.first];
            int id = node.epoch == epoch_ ? node.local : -1;
            if (id < 0 || where[id] < 0)
                pool.push_back({item.first, id, -1, 0, 0,
                                item.second.right, int(item.second.seq.size()), 0.0});
        }
        for (auto& item : pool) {
            const Node& node = trie_[item.node];
            double evidence = 0.0, decay = 1.0;
            for (int age = 1; age < epoch_; ++age) {
                if (node.seen & (1u << (epoch_ - 1 - age))) evidence += decay;
                decay *= 0.75;
            }
            const int support = item.key < 0 ? 0 : keys[item.key].support;
            const double quality = 0.65 + 0.16 * std::log2(1.0 + support)
                                        + 0.10 * std::log2(1.0 + item.uses);
            item.priority = (item.length + 25.0) * quality * (0.86 + 0.38 * evidence);
            if (node.resident) item.priority *= support ? 1.24 : 0.52;
        }

        // Enforce the pooled admission ratio on every stream prefix.
        const int limit = 123 * candidate_count_ / 1000;
        double predicted_work[2] = {
            0.45 * spent_.work[0] * rows.size() / candidate_count_,
            0.45 * spent_.work[1] * rows.size() / candidate_count_
        };
        Histogram future_hist[2]{};
        IdleCost future_idle[2];
        for (const auto& item : pool) {
            if (!item.uses) continue;
            predicted_work[item.side] += item.length;
            ++future_hist[item.side][item.length];
        }
        for (int side = 0; side < 2; ++side) future_idle[side].build(future_hist[side]);
        std::vector<std::pair<int, FragmentKey>> next;
        while (int(next.size()) < cache_cap_) {
            const double balance = std::clamp(
                (predicted_work[0] - predicted_work[1]) /
                    std::max(1.0, (predicted_work[0] + predicted_work[1]) * 0.6),
                -0.30, 0.30);
            Entry* pick = nullptr;
            double best = 0.0;
            for (auto& item : pool) {
                if (item.priority == 0.0 || (admissions_ >= limit && !trie_[item.node].resident))
                    continue;
                double value = item.priority * (1.0 + (item.side ? -balance : balance));
                if (item.uses) {
                    const auto& idle = future_idle[item.side];
                    value += 0.70 * (idle.idle - idle.changed(item.length, 0));
                }
                if (value > best) {
                    best = value;
                    pick = &item;
                }
            }
            if (!pick) break;
            auto& item = *pick;
            const bool hit = trie_[item.node].resident;
            item.priority = 0.0;
            if (item.uses) {
                predicted_work[item.side] = std::max(0.0, predicted_work[item.side] - item.length);
                --future_hist[item.side][item.length];
                future_idle[item.side].build(future_hist[item.side]);
            }
            FragmentKey fragment;
            if (item.row >= 0) {
                const auto& seq = *rows[item.row].seq;
                fragment.right = keys[item.key].side;
                fragment.seq = fragment.right ? seq.substr(item.cut) : seq.substr(0, item.cut);
            } else {
                for (const auto& old : resident_)
                    if (old.first == item.node) {
                        fragment = old.second;
                        break;
                    }
            }
            admissions_ += !hit;
            result.retain.push_back(fragment);
            next.emplace_back(item.node, std::move(fragment));
        }
        for (const auto& item : resident_) trie_[item.first].resident = false;
        for (const auto& item : next) trie_[item.first].resident = true;
        resident_.swap(next);
    }

public:
    explicit StreamPlanner(int cache_cap) : cache_cap_(cache_cap) {}

    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        ++epoch_;
        const double panel_size = panel.size();
        const double average_count_credit = std::clamp(
            0.35 * (0.438 * candidate_count_ - spent_.count[0] - spent_.count[1]),
            -0.08 * panel_size, 0.08 * panel_size);
        candidate_count_ += int(panel.size());
        int length_sum = 0;
        std::map<std::string, int> unique;
        std::vector<Row> rows;
        std::vector<int> input_order;
        std::vector<int> rows_by_length[MAXH + 1];
        for (const auto& seq : panel) {
            length_sum += int(seq.size());
            auto [it, inserted] = unique.emplace(seq, int(rows.size()));
            input_order.push_back(it->second);
            if (inserted) {
                rows_by_length[seq.size()].push_back(int(rows.size()));
                rows.push_back({&seq, 1, std::vector<Option>(seq.size())});
            } else {
                ++rows[it->second].multiplicity;
            }
        }

        std::vector<Key> keys;
        auto identify = [&](int node, int side, int len) {
            Node& entry = trie_[node];
            if (entry.epoch != epoch_) {
                entry.epoch = epoch_;
                entry.local = int(keys.size());
                const double discount = len * 0.018 * __builtin_popcount(entry.seen);
                keys.push_back({node, len, side, entry.resident, -1, 0, discount});
                entry.seen |= 1u << (epoch_ - 1);
            }
            return entry.local;
        };
        for (int i = 0; i < int(rows.size()); ++i) {
            Row& row = rows[i];
            const auto& seq = *row.seq;
            const int n = int(seq.size());
            int nodes[2][MAXH];
            int left = 0, right = 1;
            for (int len = 1; len < n; ++len) {
                left = extend(left, seq[len - 1]);
                right = extend(right, seq[n - len]);
                nodes[0][len] = left;
                nodes[1][n - len] = right;
            }
            for (int cut = 1; cut < n; ++cut) {
                const int skew = std::abs(2 * cut - n);
                Option& option = row.options[cut];
                option.skew = skew;
                for (int side = 0; side < 2; ++side) {
                    const int id = identify(nodes[side][cut], side, side ? n - cut : cut);
                    option.key[side] = id;
                    option.link[side] = keys[id].head;
                    keys[id].head = i * MAXH + cut;
                    ++keys[id].support;
                }
            }
        }

        const double balance = std::clamp(
            2.0 * (spent_.work[0] - spent_.work[1]) / std::max(1, total_length_), -0.18, 0.18);
        double work_target[2];
        for (int s = 0; s < 2; ++s) {
            const double credit = 0.37 * (0.101 * total_length_ - spent_.work[s]);
            work_target[s] = 0.101 * length_sum
                           + std::clamp(credit, -0.035 * length_sum, 0.045 * length_sum);
        }
        const double skew_credit = std::clamp(
            0.30 * (0.044 * total_length_ - spent_.skew), -0.018 * length_sum, 0.025 * length_sum);
        const double idle_credit = std::clamp(
            0.32 * (0.024 * (spent_.work[0] + spent_.work[1]) - spent_.idle[0] - spent_.idle[1]),
            -0.0025 * length_sum, 0.0035 * length_sum);
        const double average_length = length_sum / panel_size;
        Objective goal{{1.0 + balance, 1.0 - balance}, {work_target[0], work_target[1]},
                       0.13 * average_length, 0.039 * length_sum + skew_credit, idle_credit};
        goal.miss_target = int(0.438 * panel_size + average_count_credit);
        goal.miss_penalty = 0.18 * average_length;

        std::vector<int> group_order, row_order(rows.size());
        std::iota(row_order.begin(), row_order.end(), 0);
        for (int id = 0; id < int(keys.size()); ++id)
            if (keys[id].support >= 2) group_order.push_back(id);
        std::stable_sort(group_order.begin(), group_order.end(), [&](int a, int b) {
            return keys[a].support > keys[b].support;
        });

        auto improve_groups = [&](Search& search, bool reverse) {
            std::vector<Move> moves, undo, subset;
            for (int n = 2; n <= MAXH; ++n) {
                const auto& batch = rows_by_length[n];
                if (batch.size() < 2) continue;
                for (int c = 1; c < n; ++c) {
                    moves.clear();
                    for (int i : batch) moves.emplace_back(i, c);
                    search.batch(moves, undo);
                }
            }
            for (int index = 0; index < int(group_order.size()); ++index) {
                const Key& key = keys[group_order[reverse ? group_order.size() - 1 - index : index]];
                moves.clear();
                for (int at = key.head; at >= 0;) {
                    const int i = at / MAXH, cut = at % MAXH;
                    moves.emplace_back(i, cut);
                    at = rows[i].options[cut].link[key.side];
                }
                if (!search.batch(moves, undo) && moves.size() >= 3) {
                    // A shared cut can be worthwhile for only part of its group.
                    subset.clear();
                    for (auto [i, cut] : moves) {
                        const auto& prev = rows[i].options[search.cuts[i]];
                        const auto& proposed = rows[i].options[cut];
                        int hits_before = int(keys[prev.key[0]].hit) + int(keys[prev.key[1]].hit);
                        int hits_after = int(keys[proposed.key[0]].hit) + int(keys[proposed.key[1]].hit);
                        if (hits_after >= hits_before) subset.emplace_back(i, cut);
                    }
                    if (subset.size() >= 2 && subset.size() < moves.size())
                        search.batch(subset, undo);
                }
            }
        };

        auto connected = [&](const std::vector<int>& cuts) {
            std::vector<int> parent(rows.size()), first(keys.size(), -1);
            std::iota(parent.begin(), parent.end(), 0);
            auto root = [&](int i) {
                while (parent[i] != i) {
                    parent[i] = parent[parent[i]];
                    i = parent[i];
                }
                return i;
            };
            for (int i = 0; i < int(rows.size()); ++i) {
                if (!cuts[i]) continue;
                for (int id : rows[i].options[cuts[i]].key) {
                    if (first[id] >= 0) parent[root(i)] = root(first[id]);
                    else first[id] = i;
                }
            }
            std::vector<std::vector<Move>> result(rows.size());
            for (int i = 0; i < int(rows.size()); ++i)
                if (cuts[i]) result[root(i)].emplace_back(i, cuts[i]);
            return result;
        };

        std::vector<int> best;
        Stats best_stats;
        double best_score = std::numeric_limits<double>::infinity();
        for (int mode = 0; mode < 3; ++mode) {
            Search search(rows, keys, goal, seed(rows, keys, goal, mode));
            search.sweep(row_order, mode == 1);
            improve_groups(search, mode == 1);
            search.sweep(row_order, mode != 1);
            if (goal(search.stats) < best_score) {
                best_score = goal(search.stats);
                best = std::move(search.cuts);
                best_stats = search.stats;
            }
        }
        Search polished(rows, keys, goal, best);
        std::vector<int> shifted(rows.size());
        std::vector<Move> undo, moves;
        const int offset_limit = std::min(24, std::max(8, int(average_length) / 12));
        for (int offset = -offset_limit; offset <= offset_limit; ++offset) {
            for (int i = 0; i < int(rows.size()); ++i) {
                const auto& options = rows[i].options;
                const int cut = int(options.size()) / 2 + offset;
                shifted[i] = cut > 0 && cut < int(options.size()) ? cut : 0;
            }
            for (const auto& group : connected(shifted))
                if (group.size() >= 2) polished.batch(group, undo);
        }
        auto shift_components = [&](Search& search) {
            for (const auto& group : connected(search.cuts)) {
                if (group.size() < 2) continue;
                for (int offset = -offset_limit; offset <= offset_limit; ++offset) {
                    if (!offset) continue;
                    moves.clear();
                    for (auto [i, cut] : group) {
                        const auto& options = rows[i].options;
                        int shifted_cut = cut + offset;
                        if (shifted_cut <= 0 || shifted_cut >= int(options.size())) break;
                        moves.emplace_back(i, shifted_cut);
                    }
                    if (moves.size() == group.size()) search.batch(moves, undo);
                }
            }
        };
        shift_components(polished);
        improve_groups(polished, true);
        polished.sweep(row_order, false);
        if (goal(polished.stats) < best_score) {
            best = std::move(polished.cuts);
            best_stats = polished.stats;
        }

        if (goal.idle_excess(best_stats) > 0.0) {
            // Use spare work and skew budget to improve the actual four-warp packing.
            Objective packing = goal;
            packing.work_penalty = 60.0;
            packing.skew_penalty = 35.0;
            packing.idle_penalty = 29.0;
            packing.miss_penalty = 20.0 * average_length;
            for (int side = 0; side < 2; ++side)
                packing.work_target[side] = std::max<double>(best_stats.work[side], work_target[side]);
            packing.skew_target = std::max<double>(best_stats.skew, goal.skew_target);
            packing.miss_target = std::max(best_stats.count[0] + best_stats.count[1],
                                           goal.miss_target);

            Search packed(rows, keys, packing, best);
            packed.sweep(row_order, true);
            shift_components(packed);
            improve_groups(packed, false);
            packed.sweep(row_order, false);
            const Stats& trial = packed.stats;
            if (trial.work[0] <= packing.work_target[0] && trial.work[1] <= packing.work_target[1]
                && trial.skew <= packing.skew_target && trial.count[0] + trial.count[1] <= packing.miss_target
                && packing.idle_excess(trial) < packing.idle_excess(best_stats)) {
                best = std::move(packed.cuts);
                best_stats = trial;
            }
        }

        for (int side = 0; side < 2; ++side) {
            spent_.work[side] += best_stats.work[side];
            spent_.count[side] += best_stats.count[side];
            spent_.idle[side] += best_stats.idle[side];
        }
        spent_.skew += best_stats.skew;
        total_length_ += length_sum;

        EpochPlan result;
        for (int i : input_order) result.cuts.push_back(best[i]);
        retain(result, rows, keys, best);
        return result;
    }
};
// END EDIT
