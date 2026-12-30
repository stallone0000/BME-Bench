#include <iterator>
#include <limits>
#include <optional>
#include <queue>

namespace {
constexpr size_t keySpace = 3200000;
constexpr size_t keyBlocks = keySpace / 64;

uint32_t mixKey(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

uint64_t panelBits(const Panel& panel) {
    uint64_t bits = 64ULL * panel.rows;
    for (const Lane& lane : panel.lanes) bits += 64 + 16 * lane.labels.size();
    return bits;
}

uint64_t laneFields(const Lane& lane) {
    return 2 + lane.labels.size() + lane.words.size();
}

uint64_t panelFields(const Panel& panel) {
    uint64_t fields = 3;
    for (const Lane& lane : panel.lanes) fields += laneFields(lane);
    return fields;
}

Keys commonWords(const Keys& a, const Keys& b) {
    Keys result;
    if (a.empty() || b.empty()) return result;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(),
                          std::back_inserter(result));
    return result;
}

struct Cluster {
    Keys labels;
    Keys words;
    Keys sample;
    int left = -1;
    int right = -1;
};

struct Merge {
    double value;
    int left;
    int right;
    bool operator<(const Merge& other) const {
        if (value != other.value) return value < other.value;
        if (left != other.left) return left > other.left;
        return right > other.right;
    }
};

// Within a small family, collect exact support patterns without requiring
// those same keys to have no occurrences in other families.
void familyLanes(const std::vector<Cluster>& tree, int root, const Keys& excluded,
                 std::vector<Lane>& lanes) {
    Keys labels;
    std::vector<const Keys*> leaves;
    auto gather = [&](auto&& self, int id) -> void {
        const Cluster& node = tree[id];
        if (node.left < 0) {
            labels.push_back(node.labels.front());
            leaves.push_back(&node.words);
        } else {
            self(self, node.left);
            self(self, node.right);
        }
    };
    gather(gather, root);
    // Cursors keep the inversion linear in the number of leaf incidences.
    std::vector<Keys> patterns(size_t{1} << labels.size());
    std::vector<size_t> cursor(leaves.size());
    size_t skip = 0;
    while (true) {
        Key next = keySpace;
        for (size_t i = 0; i < leaves.size(); ++i)
            if (cursor[i] < leaves[i]->size()) next = std::min(next, (*leaves[i])[cursor[i]]);
        if (next == keySpace) break;
        unsigned mask = 0;
        for (size_t i = 0; i < leaves.size(); ++i) {
            if (cursor[i] < leaves[i]->size() && (*leaves[i])[cursor[i]] == next) {
                mask |= 1U << i;
                ++cursor[i];
            }
        }
        while (skip < excluded.size() && excluded[skip] < next) ++skip;
        if (skip == excluded.size() || excluded[skip] != next) patterns[mask].push_back(next);
    }

    std::vector<Lane> parts(patterns.size());
    size_t total = 0;
    for (unsigned mask = 1; mask < patterns.size(); ++mask)
        total += patterns[mask].size() * std::popcount(mask);
    const size_t cutoff = std::max<size_t>(6, total / (13 * labels.size()));
    std::vector<unsigned> choices;
    for (unsigned mask = 1; mask < patterns.size(); ++mask) {
        unsigned count = std::popcount(mask);
        if (count == 1 || patterns[mask].size() * (count - 1) >= cutoff)
            choices.push_back(mask);
    }
    std::stable_sort(choices.begin(), choices.end(), [&](unsigned a, unsigned b) {
        if (std::popcount(a) != std::popcount(b)) return std::popcount(a) > std::popcount(b);
        return patterns[a].size() > patterns[b].size();
    });
    for (unsigned mask = 1; mask < patterns.size(); ++mask) {
        if (patterns[mask].empty()) continue;
        unsigned remaining = mask;
        for (unsigned choice : choices) {
            if ((remaining & choice) != choice) continue;
            auto& words = parts[choice].words;
            words.insert(words.end(), patterns[mask].begin(), patterns[mask].end());
            remaining ^= choice;
            if (!remaining) break;
        }
    }
    for (unsigned mask = 1; mask < parts.size(); ++mask) {
        Lane& lane = parts[mask];
        if (lane.words.empty()) continue;
        for (unsigned i = 0; i < labels.size(); ++i)
            if (mask & (1U << i)) lane.labels.push_back(labels[i]);
        std::sort(lane.labels.begin(), lane.labels.end());
        std::sort(lane.words.begin(), lane.words.end());
        lanes.push_back(std::move(lane));
    }
}

using MergeOrder = std::vector<std::pair<int, int>>;

std::vector<Lane> sharedLanes(Bins bins, double lanePenalty, bool families = false,
                              const MergeOrder* replay = nullptr, MergeOrder* record = nullptr) {
    std::vector<Cluster> tree;
    tree.reserve(2 * bins.size());
    size_t total = 0;
    for (const Keys& words : bins) total += words.size();
    // Sample in key space so that an intersection survives in both children.
    const uint64_t cutoff = std::min<uint64_t>(1ULL << 32,
        ((1ULL << 32) * 448 * bins.size()) / std::max<size_t>(1, total));
    for (unsigned b = 0; b < bins.size(); ++b) {
        if (bins[b].empty()) continue;
        Cluster leaf;
        leaf.labels.push_back(b);
        leaf.words = std::move(bins[b]);
        if (!replay) {
            for (Key key : leaf.words) {
                if (mixKey(key) < cutoff) leaf.sample.push_back(key);
            }
        }
        tree.push_back(std::move(leaf));
    }

    std::vector<bool> root(tree.size(), true);
    std::priority_queue<Merge> choices;
    auto compare = [&](int i, int j) {
        const Cluster& a = tree[i];
        const Cluster& b = tree[j];
        unsigned overlap = 0;
        auto x = a.sample.begin(), y = b.sample.begin();
        while (x != a.sample.end() && y != b.sample.end()) {
            if (*x < *y) ++x;
            else if (*y < *x) ++y;
            else {
                ++overlap;
                ++x;
                ++y;
            }
        }
        if (overlap) {
            const double similarity = overlap / std::sqrt(double(a.sample.size()) * b.sample.size());
            choices.push({overlap * similarity *
                          std::sqrt(double(std::min(a.labels.size(), b.labels.size()))), i, j});
        }
    };
    auto append = [&](int left, int right) {
        const Cluster& a = tree[left];
        const Cluster& b = tree[right];
        Cluster parent;
        parent.words = commonWords(a.words, b.words);
        parent.sample = commonWords(a.sample, b.sample);
        std::merge(a.labels.begin(), a.labels.end(), b.labels.begin(), b.labels.end(),
                   std::back_inserter(parent.labels));
        parent.left = left;
        parent.right = right;
        root[left] = root[right] = false;
        int id = tree.size();
        tree.push_back(std::move(parent));
        root.push_back(true);
        return id;
    };

    if (replay) {
        for (auto [left, right] : *replay) append(left, right);
    } else {
        for (int j = 0; j < int(tree.size()); ++j) {
            for (int i = 0; i < j; ++i) compare(i, j);
        }
        while (!choices.empty()) {
            Merge next = choices.top();
            choices.pop();
            if (!root[next.left] || !root[next.right]) continue;
            int id = append(next.left, next.right);
            if (record) record->emplace_back(next.left, next.right);
            for (int i = 0; i < id; ++i) if (root[i]) compare(i, id);
        }
    }

    std::vector<Lane> lanes;
    const Keys empty;
    auto emit = [&](auto&& self, int id, const Keys& excluded) -> void {
        Cluster& node = tree[id];
        if (families && node.labels.size() >= 3 && node.labels.size() <= 8) {
            familyLanes(tree, id, excluded, lanes);
            return;
        }
        size_t count = node.words.size() - excluded.size();
        if (node.left >= 0) {
            const auto& left = tree[node.left];
            const auto& right = tree[node.right];
            auto extra = [&](const Cluster& child) {
                double weight = std::sqrt(double(child.labels.size()));
                return weight * (std::sqrt(double(child.words.size() - excluded.size())) -
                                 std::sqrt(double(child.words.size() - node.words.size())));
            };
            const double charge = std::sqrt(double(count) * node.labels.size());
            if (!count || extra(left) + extra(right) < lanePenalty * charge) {
                self(self, node.left, excluded);
                self(self, node.right, excluded);
                return;
            }
        }

        if (count) {
            Lane lane{std::move(node.labels), {}};
            if (node.left < 0 && excluded.empty()) {
                lane.words = std::move(node.words);
            } else {
                lane.words.reserve(count);
                std::set_difference(node.words.begin(), node.words.end(),
                                    excluded.begin(), excluded.end(),
                                    std::back_inserter(lane.words));
            }
            lanes.push_back(std::move(lane));
        }
        if (node.left >= 0) {
            self(self, node.left, node.words);
            self(self, node.right, node.words);
        }
    };
    for (int i = 0; i < int(tree.size()); ++i) if (root[i]) emit(emit, i, empty);
    return lanes;
}

// Extract large groups with identical support before clustering the remainder.
std::vector<Lane> supportLanes(Bins bins) {
    struct Occurrence {
        uint64_t signature = 0;
        uint16_t count = 0;
    };
    struct Group {
        Keys words;
        size_t weight;
    };

    size_t total = 0;
    for (const Keys& words : bins) total += words.size();
    if (!total) return {};
    std::vector<Occurrence> support(keySpace);
    Keys touched;
    for (size_t b = 0; b < bins.size(); ++b) {
        uint64_t tag = (uint64_t(mixKey(b + 1024)) << 32) | mixKey(b + 2048);
        for (Key word : bins[b]) {
            auto& occurrence = support[word];
            if (!occurrence.count++) touched.push_back(word);
            occurrence.signature ^= tag;
        }
    }
    std::erase_if(touched, [&](Key key) { return support[key].count < 2; });
    std::sort(touched.begin(), touched.end(), [&](Key a, Key b) {
        const auto& x = support[a];
        const auto& y = support[b];
        if (x.signature != y.signature) return x.signature < y.signature;
        return a < b;
    });

    std::vector<Group> groups;
    const size_t minimum = std::max<size_t>(10, total / (40 * bins.size()));
    for (auto first = touched.begin(); first != touched.end();) {
        auto next = first + 1;
        auto occurrence = support[*first];
        while (next != touched.end() && support[*next].signature == occurrence.signature) ++next;
        size_t size = next - first;
        if (size >= minimum && size * (occurrence.count - 1) >= 3 * minimum)
            groups.push_back({{first, next}, size * (occurrence.count - 1)});
        first = next;
    }
    std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        return a.weight > b.weight;
    });
    if (groups.size() > bins.size() / 2) groups.resize(bins.size() / 2);

    std::vector<Lane> lanes;
    std::vector<unsigned> groupIds(keySpace);
    for (auto& group : groups) {
        Lane lane;
        for (size_t b = 0; b < bins.size(); ++b) {
            if (std::binary_search(bins[b].begin(), bins[b].end(), group.words.front()))
                lane.labels.push_back(b);
        }
        if (lane.labels.size() < 2) continue;
        // Verify actual membership so even colliding signatures give a lossless cover.
        for (Key b : lane.labels) {
            group.words = commonWords(group.words, bins[b]);
        }
        lane.words = std::move(group.words);
        for (Key word : lane.words) groupIds[word] = lanes.size() + 1;
        lanes.push_back(std::move(lane));
    }
    for (Key b = 0; b < bins.size(); ++b) {
        std::erase_if(bins[b], [&](Key word) {
            unsigned id = groupIds[word];
            return id && std::binary_search(lanes[id - 1].labels.begin(),
                                            lanes[id - 1].labels.end(), b);
        });
    }
    auto rest = sharedLanes(std::move(bins), .56);
    lanes.insert(lanes.end(), std::make_move_iterator(rest.begin()),
                 std::make_move_iterator(rest.end()));
    std::stable_sort(lanes.begin(), lanes.end(), [](const Lane& a, const Lane& b) {
        return a.labels < b.labels;
    });
    std::vector<Lane> merged;
    for (Lane& lane : lanes) {
        if (merged.empty() || merged.back().labels != lane.labels) {
            merged.push_back(std::move(lane));
        } else {
            auto& words = merged.back().words;
            size_t mid = words.size();
            words.insert(words.end(), lane.words.begin(), lane.words.end());
            std::inplace_merge(words.begin(), words.begin() + mid, words.end());
        }
    }
    return merged;
}

class Incidences {
    std::vector<uint64_t> bits;
public:
    explicit Incidences(const Bins& bins) : bits(bins.size() * keyBlocks) {
        for (size_t b = 0; b < bins.size(); ++b)
            for (Key x : bins[b])
                bits[b * keyBlocks + x / 64] |= uint64_t{1} << (x % 64);
    }

    bool has(Key label, Key word) const {
        return bits[label * keyBlocks + word / 64] & (uint64_t{1} << (word % 64));
    }

    bool covers(const Panel& panel) const {
        for (const Lane& lane : panel.lanes)
            for (Key label : lane.labels)
                for (Key word : lane.words)
                    if (!has(label, word)) return false;
        return true;
    }

    void erase(const Panel& panel) {
        for (const Lane& lane : panel.lanes)
            for (Key label : lane.labels)
                for (Key word : lane.words)
                    bits[label * keyBlocks + word / 64] &= ~(uint64_t{1} << (word % 64));
    }
};

using Banks = std::array<Bins, 3>;
using Layers = std::array<Bins, 4>;
using LaneBanks = std::array<std::vector<Lane>, 4>;

LaneBanks mergePrivate(const LaneBanks& layers, size_t bins, bool includeCore) {
    LaneBanks result;
    std::vector<std::array<const Lane*, 3>> singleton(bins);
    for (unsigned bank = 0; bank < layers.size(); ++bank) {
        for (const Lane& lane : layers[bank]) {
            if (bank < 3 && (bank || includeCore) && lane.labels.size() == 1)
                singleton[lane.labels.front()][bank] = &lane;
            else
                result[bank].push_back(lane);
        }
    }
    for (size_t b = 0; b < bins; ++b) {
        const auto& parts = singleton[b];
        const unsigned bank = (parts[1] ? 1 : 0) | (parts[2] ? 2 : 0);
        unsigned count = 0;
        for (const Lane* lane : parts) count += lane != nullptr;
        if (count == 1) {
            for (const Lane* lane : parts) if (lane) result[bank].push_back(*lane);
        } else if (count > 1) {
            Lane merged{{static_cast<Key>(b)}, {}};
            for (const Lane* lane : parts) {
                if (!lane) continue;
                size_t mid = merged.words.size();
                merged.words.insert(merged.words.end(), lane->words.begin(), lane->words.end());
                std::inplace_merge(merged.words.begin(), merged.words.begin() + mid,
                                   merged.words.end());
            }
            // Keep mixed lanes apart from lanes known to depend on just one bank.
            result[3].push_back(std::move(merged));
        }
    }
    return result;
}

Layers uncovered(const Bins& bins, const Banks& sources, const Incidences* remaining,
                 unsigned firstMutable, bool combineMutable, bool separateOverlap) {
    Layers result;
    for (auto& bank : result) bank.resize(bins.size());
    for (size_t b = 0; b < bins.size(); ++b) {
        Keys empty;
        const Keys& core = b < sources[0].size() ? sources[0][b] : empty;
        const Keys& first = b < sources[firstMutable].size() ? sources[firstMutable][b] : empty;
        const Keys& other = b < sources[3 - firstMutable].size()
                            ? sources[3 - firstMutable][b] : empty;
        auto a = core.begin(), u = first.begin(), v = other.begin();
        for (Key word : bins[b]) {
            if (remaining && !remaining->has(b, word)) continue;
            while (a != core.end() && *a < word) ++a;
            if (a != core.end() && *a == word) {
                result[0][b].push_back(word);
                continue;
            }
            while (u != first.end() && *u < word) ++u;
            unsigned bank = (u != first.end() && *u == word) ? firstMutable : 3 - firstMutable;
            if (separateOverlap && bank == firstMutable) {
                while (v != other.end() && *v < word) ++v;
                if (v != other.end() && *v == word) bank = 3;
            }
            result[combineMutable ? 1 : bank][b].push_back(word);
        }
    }
    return result;
}

struct Draft {
    std::vector<const Lane*> lanes;
    unsigned bank;
};

std::vector<Draft> pack(const LaneBanks& banks, unsigned capacity, bool combineMutable,
                        bool mixTails, unsigned ordering, bool separateOverlap) {
    std::vector<Draft> result;
    std::vector<const Lane*> tails;
    for (unsigned b = 0; b < banks.size(); ++b) {
        std::vector<const Lane*> ordered;
        for (const Lane& lane : banks[b]) ordered.push_back(&lane);
        std::stable_sort(ordered.begin(), ordered.end(), [ordering](const Lane* a, const Lane* b) {
            if (ordering == 2 && (a->labels.size() > 1) != (b->labels.size() > 1))
                return a->labels.size() > 1;
            auto weight = [ordering](const Lane* lane) {
                return lane->words.size() * (ordering == 1 ? std::sqrt(lane->labels.size()) : 1);
            };
            return weight(a) > weight(b);
        });
        for (size_t i = 0; i < ordered.size();) {
            size_t end = std::min(i + capacity, ordered.size());
            if (ordering == 2 && ordered[i]->labels.size() > 1) {
                while (end > i && ordered[end - 1]->labels.size() == 1) --end;
            }
            if (mixTails && b && !(separateOverlap && b == 3) && end - i < capacity / 2) {
                tails.insert(tails.end(), ordered.begin() + i, ordered.begin() + end);
            } else {
                unsigned bank = combineMutable && b ? 3U : b;
                if (separateOverlap && b == 3) bank = 4;
                result.push_back({{ordered.begin() + i, ordered.begin() + end}, bank});
            }
            i = end;
        }
    }
    for (size_t i = 0; i < tails.size(); i += 64) {
        result.push_back({{tails.begin() + i, tails.begin() + std::min(i + 64, tails.size())}, 3});
    }
    return result;
}

using Costs = std::array<double, 5>;

struct Option {
    Costs costs;
    double falseRate;
    uint32_t rows;
    uint32_t hashes;
};

struct Shape {
    std::map<size_t, size_t> weights;
    uint64_t words = 0;
    uint64_t descriptors = 0;

    void add(const Lane& lane) {
        weights[lane.words.size()] += lane.labels.size();
        words += lane.words.size();
        descriptors += 64 + 16 * lane.labels.size();
    }

    Option option(uint32_t rows, unsigned h, unsigned bank, double incidences, double bins) const {
        double falseRate = 0;
        const double rate = rows > 1 ? h * std::log1p(-1.0 / rows) : 0;
        for (auto [size, weight] : weights) {
            const double fill = rows == 1 ? 1.0 : -std::expm1(rate * size);
            double fire = fill;
            for (unsigned i = 1; i < h; ++i) fire *= fill;
            falseRate += weight * fire;
        }
        const double bits = 64.0 * rows + descriptors;
        double risk = bits / (.975 * incidences);
        return {{bits / (4.25 * incidences), h * words / (1.108 * incidences),
                 64 * h / (13.87 * bins), bank == 4 ? .4 * risk : (bank & 1) * risk,
                 bank == 4 ? .4 * risk : ((bank >> 1) & 1) * risk},
                falseRate / (.239 * bins), rows, h};
    }
};

struct Budget {
    Costs costs{};
    double falseRate = 0;

    void adjust(const Option& option, double sign) {
        for (unsigned i = 0; i < costs.size(); ++i) costs[i] += sign * option.costs[i];
        falseRate += sign * option.falseRate;
    }
};

double excess(double value) { return std::max(0.0, value - 1); }

double merit(const Budget& total, double falseTarget) {
    const auto& c = total.costs;
    return .07 * total.falseRate + 1.9 * excess(total.falseRate / falseTarget)
         + .035 * c[0] + 3.8 * excess(c[0])
         + .012 * c[1] + 4.0 * excess(c[1])
         + .015 * c[2] + 3.0 * excess(c[2])
         + .041 * std::max(c[3], c[4]) + .24 * (excess(c[3]) + excess(c[4]));
}

struct Sizing {
    std::vector<Option> options;
    double value = std::numeric_limits<double>::infinity();
};

Sizing sizeDrafts(const std::vector<Draft>& drafts, const Budget& fixed,
                  uint64_t fixedBits, uint64_t incidences, size_t bins, double falseTarget) {
    std::vector<std::vector<Option>> options;
    std::vector<Shape> shapes;
    const uint32_t maxRows = std::min<uint64_t>(2000000, 800000000 / 64);
    for (const Draft& draft : drafts) {
        Shape& shape = shapes.emplace_back();
        for (const Lane* lane : draft.lanes) shape.add(*lane);
        auto& list = options.emplace_back();
        const uint32_t limit = std::min<uint64_t>({maxRows, 22 * shape.weights.rbegin()->first,
             std::max<uint64_t>(1, (incidences * 5) / 64)});
        for (unsigned h = 1; h <= 5; ++h) {
            for (uint32_t rows = 1;;) {
                Option candidate = shape.option(rows, h, draft.bank, incidences, bins);
                if (rows == 1 || candidate.falseRate < list.back().falseRate)
                    list.push_back(candidate);
                if (rows == limit) break;
                rows = std::min(limit, rows + std::max(1U, rows / 11));
            }
        }
    }

    Sizing best;
    std::vector<size_t> chosen(options.size()), bestChoices(options.size());
    auto consider = [&](const Budget& budget) {
        double score = merit(budget, falseTarget);
        auto bits = uint64_t(std::llround(budget.costs[0] * (4.25 * incidences)));
        if (bits <= 800000000 && score < best.value) {
            best.value = score;
            bestChoices = chosen;
        }
    };

    // Price each resource separately. Trying different prices also finds hash
    // choices that a single greedy row allocation would miss.
    for (double risk : {0.11, 0.32, 0.0}) {
        Costs prices{.65, .3, .14, risk, risk};
        constexpr Costs maxPrice{4.0, 4.0, 3.0, .55, .55};
        for (unsigned iteration = 0; iteration < 42; ++iteration) {
            Budget total = fixed;
            for (size_t j = 0; j < options.size(); ++j) {
                double minimum = std::numeric_limits<double>::infinity();
                for (size_t k = 0; k < options[j].size(); ++k) {
                    const Option& option = options[j][k];
                    double score = option.falseRate;
                    for (unsigned i = 0; i < prices.size(); ++i) score += prices[i] * option.costs[i];
                    if (score < minimum) {
                        minimum = score;
                        chosen[j] = k;
                    }
                }
                total.adjust(options[j][chosen[j]], 1);
            }
            consider(total);
            double step = .63 / std::sqrt(1.0 + .25 * iteration);
            for (unsigned i = 0; i < prices.size(); ++i) {
                double floor = i >= 3 ? risk : .015;
                prices[i] = std::clamp(prices[i] + step * (total.costs[i] - 1),
                                       floor, maxPrice[i]);
            }
        }
    }

    if (!std::isfinite(best.value)) {
        // Each list starts with a one-row, one-hash panel.
        std::fill(bestChoices.begin(), bestChoices.end(), 0);
    }
    chosen = bestChoices;
    Budget total = fixed;
    for (size_t j = 0; j < options.size(); ++j) total.adjust(options[j][chosen[j]], 1);
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < options.size(); ++i) {
            size_t j = pass % 2 ? options.size() - 1 - i : i;
            total.adjust(options[j][chosen[j]], -1);
            double score = std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < options[j].size(); ++k) {
                Budget trial = total;
                trial.adjust(options[j][k], 1);
                if (trial.costs[0] * (4.25 * incidences) > 800000000.1) continue;
                double value = merit(trial, falseTarget);
                if (value < score) {
                    score = value;
                    chosen[j] = k;
                }
            }
            total.adjust(options[j][chosen[j]], 1);
        }
        consider(total);
    }

    best.options.reserve(options.size());
    total = fixed;
    for (size_t j = 0; j < options.size(); ++j) {
        best.options.push_back(options[j][bestChoices[j]]);
        total.adjust(best.options.back(), 1);
    }
    if (fixedBits > 800000000 || !std::isfinite(best.value)) return best;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (size_t j = 0; j < best.options.size(); ++j) {
            Option selected = best.options[j];
            total.adjust(selected, -1);
            int step = std::max(1U, selected.rows / (pass ? 160 : 54));
            for (int offset = -4; offset <= 4; ++offset) {
                int rows = int(best.options[j].rows) + offset * step;
                if (rows < 1 || rows > int(maxRows)) continue;
                auto trial = shapes[j].option(rows, selected.hashes, drafts[j].bank, incidences, bins);
                Budget changed = total;
                changed.adjust(trial, 1);
                double value = merit(changed, falseTarget);
                if (value < best.value && changed.costs[0] * (4.25 * incidences) <= 800000000.1) {
                    best.value = value;
                    selected = trial;
                }
            }
            best.options[j] = selected;
            total.adjust(selected, 1);
        }
    }
    return best;
}

bool samePanel(const Panel& a, const Panel& b) {
    if (a.rows != b.rows || a.hashes != b.hashes || a.lanes.size() != b.lanes.size()) return false;
    for (size_t j = 0; j < a.lanes.size(); ++j) {
        if (a.lanes[j].labels != b.lanes[j].labels || a.lanes[j].words != b.lanes[j].words) return false;
    }
    return true;
}
} // namespace

Layout HIBF::partition(const Bins& bins) {
    uint64_t incidences = 0;
    for (const Keys& words : bins) incidences += words.size();

    // Record publication costs and source dependencies. The driver owns
    // the previous panel images.
    const Panel* history = previous.empty() || saved[0].empty() ? nullptr : &saved[0].front();
    const uint64_t lastRetired = history ? history->rows : 0;
    const uint64_t publishedFields = history ? history->hashes : 0;
    const Panel* forecasts = history && saved[0].size() > 1 ? &saved[0][1] : nullptr;
    const unsigned epoch = forecasts ? std::min(4U, forecasts->hashes) : 0;
    const double estimatedFalseSpent = forecasts ? forecasts->rows / 10000.0 : 0;
    const double falseTarget = 1 + std::clamp((epoch - estimatedFalseSpent) / (5 - epoch), -.08, .16);
    // Allow room for the result cells in five maximal batches.
    constexpr uint64_t layoutFieldLimit = (384ULL << 18) - 5ULL * (2400 * 512 + 2400 + 512);
    constexpr double targetFields = layoutFieldLimit / 5.0;
    std::vector<unsigned> oldBanks(previous.size(), 3);
    if (history && history->lanes.size() == previous.size()) {
        for (size_t p = 0; p < previous.size(); ++p) oldBanks[p] = history->lanes[p].labels.front();
    }

    std::vector<bool> valid(previous.size());
    uint64_t oldBits = 0;
    if (!previous.empty()) {
        Incidences present(bins);
        for (size_t p = 0; p < previous.size(); ++p) {
            oldBits += panelBits(previous[p]);
            valid[p] = present.covers(previous[p]);
            // After a withdrawal, a surviving panel may now be supplied by
            // the other mutable bank.
            if (valid[p] && refresh && ((oldBanks[p] & refresh) || oldBanks[p] == 4)) {
                auto coveredBy = [&](unsigned bank) {
                    for (const Lane& lane : previous[p].lanes) {
                        for (Key label : lane.labels) {
                            if (label >= sources[bank].size() ||
                                !std::includes(sources[bank][label].begin(),
                                               sources[bank][label].end(),
                                               lane.words.begin(), lane.words.end()))
                                return false;
                        }
                    }
                    return true;
                };
                if (oldBanks[p] == 4) {
                    if (!coveredBy(refresh)) oldBanks[p] = 3 - refresh;
                } else {
                    if (!coveredBy(refresh)) {
                        oldBanks[p] = coveredBy(3 - refresh) ? 3 - refresh : 3;
                    } else {
                        oldBanks[p] = refresh;
                    }
                }
            }
        }
    }

    Layout bestLayout;
    std::vector<unsigned> bestBanks;
    double bestValue = std::numeric_limits<double>::infinity();
    std::vector<std::vector<size_t>> tried;
    for (unsigned preserve = 0; preserve < (previous.empty() ? 1U : 4U); ++preserve) {
        std::vector<size_t> kept;
        for (size_t p = 0; p < previous.size(); ++p) {
            if (!valid[p] || preserve == 3 || (preserve == 2 && oldBanks[p])) continue;
            if (preserve == 1 && (oldBanks[p] & refresh)) continue;
            kept.push_back(p);
        }
        if (std::find(tried.begin(), tried.end(), kept) != tried.end()) continue;
        tried.push_back(kept);

        uint64_t keptBits = 0;
        uint64_t keptFields = 1;
        Budget fixed;
        for (size_t p : kept) {
            keptBits += panelBits(previous[p]);
            keptFields += panelFields(previous[p]);
            Shape shape;
            for (const Lane& lane : previous[p].lanes) shape.add(lane);
            fixed.adjust(shape.option(previous[p].rows, previous[p].hashes,
                                       oldBanks[p], incidences, bins.size()), 1);
        }
        const uint64_t newlyRetired = oldBits - keptBits;
        const double quarantine = (newlyRetired + lastRetired) / (2.00 * incidences);
        const double retirementPenalty = .08 * quarantine + 5 * excess(quarantine)
                                       + .65 * excess(newlyRetired / (1.03 * incidences));
        if (retirementPenalty >= bestValue) continue;

        const unsigned first = refresh == 1 ? 2 : 1;
        std::optional<Incidences> remaining;
        if (!kept.empty()) {
            remaining.emplace(bins);
            for (size_t p : kept) remaining->erase(previous[p]);
        }
        std::array<MergeOrder, 4> mergeOrders;
        for (unsigned variant = 0; variant < 6; ++variant) {
            const bool combine = variant == 3;
            const bool separateOverlap = variant == 4;
            const bool families = variant == 5;
            if (families && bestValue < .17 + retirementPenalty) continue;
            Layers layers = uncovered(bins, sources, remaining ? &*remaining : nullptr,
                                      first, combine, separateOverlap);
            if (separateOverlap) {
                size_t overlap = 0;
                for (const Keys& words : layers[3]) overlap += words.size();
                if (overlap < incidences / 30 || !overlap) continue;
            }
            LaneBanks lanes;
            for (unsigned bank = 0; bank < layers.size(); ++bank) {
                if (variant == 2) lanes[bank] = supportLanes(std::move(layers[bank]));
                else lanes[bank] = sharedLanes(std::move(layers[bank]),
                    variant == 1 || separateOverlap || families ? .46 : .97, families,
                    variant == 1 || families ? &mergeOrders[bank] : nullptr,
                    variant == 0 ? &mergeOrders[bank] : nullptr);
            }

            auto evaluate = [&](const LaneBanks& arranged, unsigned count) {
                for (unsigned packing = 0; packing < count; ++packing) {
                    auto drafts = pack(arranged, packing == 1 ? 48 : 64, combine, packing == 2,
                                       packing >= 3 ? packing - 2 : 0, separateOverlap);
                    if (drafts.size() + kept.size() > 128) continue;
                    uint64_t fields = keptFields + 3 * drafts.size();
                    for (const Draft& draft : drafts)
                        for (const Lane* lane : draft.lanes) fields += laneFields(*lane);
                    const double certificatePenalty = .6 * excess(fields / targetFields)
                        + 8 * excess(double(publishedFields + fields) / layoutFieldLimit);
                    if (retirementPenalty + certificatePenalty >= bestValue) continue;
                    Sizing sizing = sizeDrafts(drafts, fixed, keptBits, incidences, bins.size(), falseTarget);
                    double value = sizing.value + retirementPenalty + certificatePenalty;
                    if (value >= bestValue) continue;
                    bestValue = value;
                    bestLayout.clear();
                    bestBanks.clear();
                    for (size_t p : kept) {
                        bestLayout.push_back(previous[p]);
                        bestBanks.push_back(oldBanks[p]);
                    }
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        Panel panel{sizing.options[i].rows, sizing.options[i].hashes, {}};
                        for (const Lane* lane : drafts[i].lanes) panel.lanes.push_back(*lane);
                        bestLayout.push_back(std::move(panel));
                        bestBanks.push_back(drafts[i].bank);
                    }
                }
            };
            evaluate(lanes, 5);
            if (!combine && !separateOverlap && (variant != 0 || bestValue > .20 + retirementPenalty)) {
                evaluate(mergePrivate(lanes, bins.size(), false), 3);
                if (bestValue > .19 + retirementPenalty)
                    evaluate(mergePrivate(lanes, bins.size(), true), 3);
            }
            // There is no residual to regroup if the kept panels cover everything.
            if (std::all_of(lanes.begin(), lanes.end(), [](const auto& bank) { return bank.empty(); }))
                break;
        }
        if (kept.size() == previous.size() && bestLayout.size() == previous.size()) break;
    }

    uint64_t retired = oldBits;
    for (const Panel& old : previous) {
        if (std::any_of(bestLayout.begin(), bestLayout.end(),
                        [&](const Panel& next) { return samePanel(old, next); })) {
            retired -= panelBits(old);
        }
    }
    uint64_t cumulativeFields = publishedFields + 1;
    double estimatedFalse = estimatedFalseSpent;
    for (const Panel& panel : bestLayout) {
        cumulativeFields += panelFields(panel);
        Shape shape;
        for (const Lane& lane : panel.lanes) shape.add(lane);
        estimatedFalse += shape.option(panel.rows, panel.hashes, 0, incidences, bins.size()).falseRate;
    }
    Panel record{static_cast<uint32_t>(retired), static_cast<uint32_t>(cumulativeFields), {}};
    for (unsigned bank : bestBanks) record.lanes.push_back({{bank}, {}});
    saved[0].clear();
    saved[0].push_back(std::move(record));
    // The safety margin for false dispatch comes from filter occupancy estimates.
    saved[0].push_back({static_cast<uint32_t>(std::llround(estimatedFalse * 10000)), epoch + 1, {}});
    return bestLayout;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    const size_t binCount = bins.size();
    std::vector<uint32_t> columns(binCount), totals(queries.size());
    std::vector<int> wordIds(keySpace, -1);
    Keys words;
    for (const auto& query : queries) {
        for (Key word : query.words) {
            if (wordIds[word] >= 0) continue;
            wordIds[word] = words.size();
            words.push_back(word);
        }
    }

    const size_t blocks = (binCount + 63) / 64;
    std::vector<uint64_t> evidence(words.size() * blocks);
    for (const Panel& panel : panels) {
        auto filter = buildSingleIBF(panel);
        std::vector<uint64_t> labels(panel.lanes.size() * blocks);
        for (size_t j = 0; j < panel.lanes.size(); ++j) {
            for (Key b : panel.lanes[j].labels) labels[j * blocks + b / 64] |= 1ULL << (b % 64);
        }
        for (size_t i = 0; i < words.size(); ++i) {
            auto hits = filter.probe(words[i]);
            while (hits) {
                size_t lane = std::countr_zero(hits);
                hits &= hits - 1;
                for (size_t k = 0; k < blocks; ++k) evidence[i * blocks + k] |= labels[lane * blocks + k];
            }
        }
    }

    std::vector<unsigned> approximate(binCount);
    for (size_t q = 0; q < queries.size(); ++q) {
        const Query& query = queries[q];
        std::fill(approximate.begin(), approximate.end(), 0);
        for (Key word : query.words) {
            size_t offset = wordIds[word] * blocks;
            for (size_t k = 0; k < blocks; ++k) {
                uint64_t hits = evidence[offset + k];
                while (hits) {
                    ++approximate[k * 64 + std::countr_zero(hits)];
                    hits &= hits - 1;
                }
            }
        }
        const unsigned threshold = query.percent * query.words.size();
        for (size_t b = 0; b < binCount; ++b) {
            unsigned assigned = 0;
            if (100 * approximate[b] >= threshold) {
                unsigned exact = 0;
                for (Key word : query.words) {
                    exact += std::binary_search(bins[b].begin(), bins[b].end(), word);
                }
                assigned = 100 * exact >= threshold;
            }
            totals[q] += assigned;
            columns[b] += assigned;
            put32(approximate[b] + 256 * assigned);
        }
    }
    for (uint32_t total : totals) put32(total);
    for (uint32_t total : columns) put32(total);
}
