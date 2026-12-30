#include <iterator>
#include <limits>
#include <queue>

namespace {

struct CoverNode {
    int parent = -1;
    int left = -1;
    int right = -1;
    Keys labels;
    Keys common;
};

uint64_t layoutHash(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Sketches {
    size_t stride;
    std::vector<uint64_t> bits;
    std::vector<unsigned> sizes;
};

Sketches sampleBins(const Bins& bins) {
    std::vector<uint8_t> present(wordCount);
    for (const auto& words : bins) {
        for (Key word : words) present[word] = 1;
    }
    const auto distinct = std::accumulate(present.begin(), present.end(), size_t{0});
    constexpr size_t sampleSize = 16384;
    const uint64_t largest = std::numeric_limits<uint64_t>::max();
    const uint64_t rate = distinct <= sampleSize ? largest : largest / distinct * sampleSize;
    std::vector<int> sample(wordCount, -1);
    size_t used = 0;
    for (Key word = 0; word < wordCount; ++word) {
        if (present[word] && layoutHash(word) <= rate) sample[word] = used++;
    }

    const size_t stride = (used + 63) / 64;
    Sketches result{stride, std::vector<uint64_t>((2 * bins.size() - 1) * stride),
                    std::vector<unsigned>(2 * bins.size() - 1)};
    for (size_t b = 0; b < bins.size(); ++b) {
        uint64_t* bits = result.bits.data() + b * stride;
        for (Key word : bins[b]) {
            if (sample[word] < 0) continue;
            const unsigned i = sample[word];
            bits[i / 64] |= 1ULL << (i % 64);
            ++result.sizes[b];
        }
    }
    return result;
}

struct Join {
    double score;
    int left;
    int right;

    bool operator<(const Join& other) const {
        if (score != other.score) return score < other.score;
        if (left != other.left) return left > other.left;
        return right > other.right;
    }
};

// Build a hierarchy of nested sets of labels. Every node owns the common
// words of its labels minus the common words already owned by its ancestors.
std::vector<CoverNode> makeTree(const Bins& bins, Sketches sketches, int method) {
    const int count = bins.size();
    std::vector<CoverNode> nodes;
    nodes.reserve(2 * count - 1);
    for (int b = 0; b < count; ++b) nodes.push_back({-1, -1, -1, {Key(b)}, {}});
    auto common = [&](int i) -> const Keys& {
        return i < count ? bins[i] : nodes[i].common;
    };

    const size_t stride = sketches.stride;
    std::priority_queue<Join> joins;
    auto consider = [&](int a, int b) {
        const auto& x = nodes[a];
        const auto& y = nodes[b];
        const size_t nx = x.labels.size();
        const size_t ny = y.labels.size();
        unsigned overlap = 0;
        for (size_t i = 0; i < stride; ++i) {
            overlap += std::popcount(sketches.bits[a * stride + i] &
                                     sketches.bits[b * stride + i]);
        }
        const double sx = sketches.sizes[a];
        const double sy = sketches.sizes[b];
        const double small = std::min(sx, sy);
        const double large = std::max(sx, sy);
        double score = 0;
        if (overlap) {
            const double balance = double(std::min(nx, ny)) / std::max(nx, ny);
            switch (method) {
                case 0: score = overlap / (sx + sy - overlap) * (0.8 + 0.2 * balance); break;
                case 1: score = overlap / small * std::pow(small / large, 0.25) *
                                (0.7 + 0.3 * balance); break;
                case 2: score = overlap / std::pow(sx * sy, 0.30) *
                                (0.65 + 0.35 * balance); break;
                default: score = overlap / (0.65 * small + 0.35 * large) *
                                 (0.4 + 0.6 * balance); break;
            }
        }
        joins.push({score, a, b});
    };

    for (int b = 0; b < count; ++b) {
        for (int a = 0; a < b; ++a) consider(a, b);
    }
    while (!joins.empty()) {
        const auto [score, a, b] = joins.top();
        joins.pop();
        if (nodes[a].parent >= 0 || nodes[b].parent >= 0) continue;
        const int id = nodes.size();
        CoverNode merged;
        merged.left = a;
        merged.right = b;
        merged.labels.reserve(nodes[a].labels.size() + nodes[b].labels.size());
        std::merge(nodes[a].labels.begin(), nodes[a].labels.end(),
                   nodes[b].labels.begin(), nodes[b].labels.end(),
                   std::back_inserter(merged.labels));

        const Keys& aw = common(a);
        const Keys& bw = common(b);
        std::set_intersection(aw.begin(), aw.end(), bw.begin(), bw.end(),
                              std::back_inserter(merged.common));

        nodes[a].parent = nodes[b].parent = id;
        nodes.push_back(std::move(merged));
        for (size_t i = 0; i < stride; ++i) {
            const uint64_t bits = sketches.bits[a * stride + i] &
                                  sketches.bits[b * stride + i];
            sketches.bits[id * stride + i] = bits;
            sketches.sizes[id] += std::popcount(bits);
        }
        for (int i = 0; i < id; ++i) {
            if (nodes[i].parent < 0) consider(i, id);
        }
    }
    return nodes;
}

struct LaneSize {
    int node;
    unsigned labels;
    unsigned words;
    unsigned offset = 0;
};

struct TreeCut {
    const std::vector<CoverNode>& tree;
    const size_t binCount;
    std::vector<unsigned> words;
    std::vector<uint8_t> keep;
    std::vector<std::vector<int>> children;
    std::vector<int> parent;
    size_t labelCount = 0;

    TreeCut(const std::vector<CoverNode>& nodes, const Bins& bins)
        : tree(nodes), binCount(bins.size()), words(nodes.size()),
          keep(nodes.size(), 1), children(nodes.size()), parent(nodes.size()) {
        for (size_t i = 0; i < tree.size(); ++i) {
            const int p = tree[i].parent;
            const size_t common = i < binCount ? bins[i].size() : tree[i].common.size();
            words[i] = common - (p < 0 ? 0 : tree[p].common.size());
            parent[i] = p;
            if (p >= 0) children[p].push_back(i);
            if (words[i]) labelCount += tree[i].labels.size();
        }
        for (size_t i = binCount; i < tree.size(); ++i) {
            if (!words[i]) drop(i);
        }
    }

    void drop(int node) {
        keep[node] = 0;
        if (words[node]) labelCount -= tree[node].labels.size();
        const int p = parent[node];
        if (p >= 0) {
            auto& siblings = children[p];
            siblings.erase(std::find(siblings.begin(), siblings.end(), node));
            siblings.insert(siblings.end(), children[node].begin(), children[node].end());
        }
        for (int child : children[node]) {
            parent[child] = p;
            if (!words[child] && words[node]) labelCount += tree[child].labels.size();
            words[child] += words[node];
        }
    }

    bool prune() {
        int best = -1;
        double price = std::numeric_limits<double>::infinity();
        for (size_t i = binCount; i < tree.size(); ++i) {
            if (!keep[i]) continue;
            size_t newLabels = 0;
            for (int child : children[i]) {
                if (!words[child]) newLabels += tree[child].labels.size();
            }
            const size_t saved = tree[i].labels.size() - newLabels;
            if (!saved) continue;
            const double cost = double(words[i]) * (children[i].size() - 1) / saved;
            if (cost < price) {
                price = cost;
                best = i;
            }
        }
        if (best < 0) return false;
        drop(best);
        return true;
    }

    std::vector<LaneSize> lanes() const {
        std::vector<LaneSize> result;
        for (size_t i = 0; i < tree.size(); ++i) {
            if (keep[i] && words[i]) result.push_back({int(i), unsigned(tree[i].labels.size()),
                                                       words[i]});
        }
        return result;
    }
};

struct PanelPlan {
    unsigned rows;
    unsigned hashes;
    std::vector<LaneSize> lanes;
};

struct LayoutPlan {
    double cost = std::numeric_limits<double>::infinity();
    double dispatch = std::numeric_limits<double>::infinity();
    std::vector<PanelPlan> panels;
};

struct Limits {
    unsigned rows;
    unsigned peak;
    unsigned reads;
    unsigned writes;
};

struct Point {
    unsigned rows;
    double cost;
};

struct Segment {
    double gain;
    unsigned end;
    unsigned panel;
    unsigned hashes;
};

// Estimate false dispatches from Bloom occupancy and the lane's share
// of the reference incidences.
double laneDispatch(const LaneSize& lane, unsigned hashes, unsigned rows, double incidences) {
    const double occupied = -std::expm1(-double(hashes) * lane.words / rows);
    double probability = occupied;
    for (unsigned i = 1; i < hashes; ++i) probability *= occupied;
    const double membership = 0.65 * lane.words / wordCount +
                              0.35 * lane.words * lane.labels / incidences;
    return lane.labels * (1 - membership) * probability;
}

class PanelSizing {
    static constexpr unsigned maxHashes = 5;
    const Limits limits;
    const std::vector<PanelPlan>& panels;
    const double incidences;
    std::vector<std::array<std::vector<Point>, maxHashes + 1>> curves;
    std::vector<Segment> segments;
    std::vector<unsigned> mass;

    double dispatch(unsigned panel, unsigned h, unsigned n) const {
        double result = 0;
        for (const auto& lane : panels[panel].lanes) {
            result += laneDispatch(lane, h, n, incidences);
        }
        return result;
    }

    double allocate(const std::vector<unsigned>& hashes,
                    std::vector<unsigned>* allocation = nullptr) const {
        unsigned remaining = limits.rows - panels.size();
        double cost = 0;
        std::vector<unsigned> rows(panels.size(), 1);
        for (size_t p = 0; p < panels.size(); ++p) cost += curves[p][hashes[p]].front().cost;
        for (const auto& segment : segments) {
            if (!remaining) break;
            const unsigned p = segment.panel;
            if (hashes[p] != segment.hashes) continue;
            const unsigned step = std::min(remaining, segment.end - rows[p]);
            remaining -= step;
            rows[p] += step;
            cost -= step * segment.gain;
        }
        if (allocation) {
            *allocation = std::move(rows);
            cost = 0;
            for (size_t p = 0; p < panels.size(); ++p) {
                cost += dispatch(p, hashes[p], (*allocation)[p]);
            }
        }
        return cost;
    }

public:
    PanelSizing(Limits budget, const std::vector<PanelPlan>& groups, size_t total)
        : limits(budget), panels(groups), incidences(total),
          curves(groups.size()), mass(groups.size()) {
        std::vector<unsigned> grid{1};
        while (grid.back() < limits.peak) {
            const unsigned next = std::max(grid.back() + 1, unsigned(grid.back() * 1.16));
            grid.push_back(std::min(limits.peak, next));
        }
        for (size_t p = 0; p < panels.size(); ++p) {
            for (const auto& lane : panels[p].lanes) mass[p] += lane.words;
            const unsigned maxUseful = std::min({maxHashes,
                1 + limits.reads - unsigned(panels.size()), limits.writes / mass[p]});
            for (unsigned h = 1; h <= maxUseful; ++h) {
                auto& curve = curves[p][h];
                for (unsigned rows : grid) {
                    const Point point{rows, dispatch(p, h, rows)};
                    while (curve.size() >= 2) {
                        const Point& last = curve.back();
                        const Point& previous = curve[curve.size() - 2];
                        if ((previous.cost - last.cost) * (rows - last.rows) >
                            (last.cost - point.cost) * (last.rows - previous.rows)) break;
                        curve.pop_back();
                    }
                    curve.push_back(point);
                }
                for (size_t i = 1; i < curve.size(); ++i) {
                    segments.push_back({
                        (curve[i - 1].cost - curve[i].cost) / (curve[i].rows - curve[i - 1].rows),
                        curve[i].rows, unsigned(p), h
                    });
                }
            }
        }
        std::stable_sort(segments.begin(), segments.end(), [](auto& a, auto& b) {
            return a.gain > b.gain;
        });
    }

    double optimize(std::vector<PanelPlan>& result, bool thorough) const {
        std::vector<unsigned> hashes(panels.size(), 1);
        unsigned reads = panels.size();
        unsigned writes = std::accumulate(mass.begin(), mass.end(), 0U);
        double cost = allocate(hashes);
        std::vector<unsigned> initial;
        unsigned initialReads = 0, initialWrites = 0;
        bool feasible = true;
        for (size_t p = 0; p < panels.size(); ++p) {
            const unsigned h = panels[p].hashes;
            initial.push_back(h);
            initialReads += h;
            initialWrites += h * mass[p];
            feasible &= !curves[p][h].empty();
        }
        if (feasible && initialReads <= limits.reads && initialWrites <= limits.writes) {
            const double previous = allocate(initial);
            if (previous < cost) {
                hashes = std::move(initial);
                reads = initialReads;
                writes = initialWrites;
                cost = previous;
            }
        }
        auto improve = [&](bool exchanges) {
            double best = cost - 1e-7;
            size_t first = panels.size(), second = panels.size();
            int change = 0;
            for (size_t p = 0; p < panels.size(); ++p) {
                const unsigned h = hashes[p];
                if (h > 1) {
                    --hashes[p];
                    const double candidate = allocate(hashes);
                    if (candidate < best) {
                        best = candidate;
                        first = p;
                        second = panels.size();
                        change = -1;
                    }
                    hashes[p] = h;
                }
                if (h == maxHashes || curves[p][h + 1].empty()) continue;
                ++hashes[p];
                if (reads < limits.reads && writes + mass[p] <= limits.writes) {
                    const double candidate = allocate(hashes);
                    if (candidate < best) {
                        best = candidate;
                        first = p;
                        second = panels.size();
                        change = 1;
                    }
                }
                if (exchanges) {
                    for (size_t q = 0; q < panels.size(); ++q) {
                        if (q == p || hashes[q] == 1 ||
                            writes + mass[p] > limits.writes + mass[q]) continue;
                        --hashes[q];
                        const double candidate = allocate(hashes);
                        if (candidate < best) {
                            best = candidate;
                            first = p;
                            second = q;
                            change = 1;
                        }
                        ++hashes[q];
                    }
                }
                hashes[p] = h;
            }
            if (first == panels.size()) return false;
            hashes[first] += change;
            reads += change;
            writes += change * int(mass[first]);
            if (second != panels.size()) {
                --hashes[second];
                --reads;
                writes -= mass[second];
            }
            cost = best;
            return true;
        };
        while (improve(false)) {}
        if (thorough) {
            while (improve(true)) {}
        }

        std::vector<unsigned> rows;
        cost = allocate(hashes, &rows);
        for (size_t p = 0; p < panels.size(); ++p) {
            result[p].rows = rows[p];
            result[p].hashes = hashes[p];
        }
        return cost;
    }
};

std::vector<LaneSize> orderLanes(std::vector<LaneSize> lanes, double weighting) {
    std::vector<double> weights;
    weights.reserve(lanes.size());
    for (const auto& lane : lanes) {
        weights.push_back(lane.words * std::pow(double(lane.labels), weighting));
    }
    std::vector<size_t> order(lanes.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (weights[a] != weights[b]) return weights[a] > weights[b];
        if (lanes[a].node != lanes[b].node) return lanes[a].node < lanes[b].node;
        return lanes[a].offset < lanes[b].offset;
    });
    std::vector<LaneSize> sorted;
    sorted.reserve(lanes.size());
    for (size_t i : order) sorted.push_back(lanes[i]);
    return sorted;
}

std::vector<PanelPlan> packLanes(const std::vector<LaneSize>& ordered, unsigned firstWidth) {
    std::vector<PanelPlan> result;
    for (size_t i = 0; i < ordered.size(); ) {
        const size_t end = std::min(i + (i == 0 ? firstWidth : 64), ordered.size());
        result.push_back({1, 1, {ordered.begin() + i, ordered.begin() + end}});
        i = end;
    }
    return result;
}

struct Budget {
    unsigned storage;
    unsigned writes;
    unsigned reads;
    unsigned peak;
    unsigned fanout;
};

constexpr Budget lean{2560, 638, 3600, 3730, 4370};
constexpr Budget economical{2760, 675, 3740, 3880, 4580};
constexpr Budget standard{2890, 705, 3800, 3950, 4730};
constexpr Budget extended{2960, 740, 3850, 3980, 4830};
constexpr Budget maximum{3075, 785, 3900, 4000, 4940};

LayoutPlan sizeLayout(std::vector<PanelPlan> panels, size_t labels, size_t laneCount,
                      size_t words, size_t bins, size_t incidences, const Budget& budget,
                      bool thorough) {
    const size_t descriptors = 64 * laneCount + 16 * labels;
    const size_t bits = std::min<size_t>(800000000, incidences * budget.storage / 1000);
    const unsigned rows = bits > descriptors ? (bits - descriptors) / 64 : 0;
    const unsigned peak = std::min<size_t>(2000000, incidences * budget.peak / (1000 * bins));
    const unsigned reads = bins * budget.reads / 64000;
    const unsigned writes = incidences * budget.writes / 1000;
    if (labels * 1000 > bins * budget.fanout || panels.size() > reads ||
        panels.size() > rows || words > writes || !peak) return {};

    PanelSizing sizing({rows, peak, reads, writes}, panels, incidences);
    const double dispatch = sizing.optimize(panels, thorough) / bins;
    size_t rowSum = 0, readSum = 0, writeSum = 0, maxRows = 0;
    for (const auto& panel : panels) {
        rowSum += panel.rows;
        readSum += panel.hashes;
        maxRows = std::max(maxRows, size_t(panel.rows));
        for (const auto& lane : panel.lanes) writeSum += panel.hashes * lane.words;
    }

    // Reward slack below the mean budgets and penalize an overage more
    // strongly. A dispatch estimate close to the ceiling warrants spending
    // more of the available budget.
    const auto resource = [](double value, double average, double savings, double overage) {
        const double relative = value / average - 1;
        return relative * (relative < 0 ? savings : overage);
    };
    const double penalty =
        resource(double(64 * rowSum + descriptors) / incidences, 2.89, 0.050, 0.30) +
        resource(double(writeSum) / incidences, 0.705, 0.025, 0.18) +
        resource(64.0 * readSum / bins, 3.80, 0.012, 0.15) +
        resource(double(maxRows * bins) / incidences, 3.95, 0.007, 0.15) +
        resource(double(labels) / bins, 4.73, 0.010, 0.12);
    const double risk = 1.75 * std::max(0.0, dispatch - 0.204);
    const double collisionCost = 0.55 * dispatch + 0.45 * std::max(0.0, dispatch - 0.17);
    return {collisionCost + penalty + risk, dispatch, std::move(panels)};
}

// Reassign lanes between panels with the current row and hash counts.
// Candidate sizing starts from size-ordered packs, so these exchanges can
// place high-fanout lanes where an additional hash is most effective.
bool exchangeLanes(std::vector<PanelPlan>& panels, size_t incidences, const Budget& budget) {
    std::vector<LaneSize> lanes;
    std::vector<size_t> owners;
    std::vector<size_t> widths;
    int64_t writes = 0;
    for (size_t p = 0; p < panels.size(); ++p) {
        widths.push_back(panels[p].lanes.size());
        for (const auto& lane : panels[p].lanes) {
            lanes.push_back(lane);
            owners.push_back(p);
            writes += panels[p].hashes * lane.words;
        }
    }
    const int64_t limit = incidences * budget.writes / 1000;
    const size_t width = panels.size();
    std::vector<double> dispatch(lanes.size() * width);
    for (size_t i = 0; i < lanes.size(); ++i) {
        for (size_t p = 0; p < width; ++p) {
            dispatch[i * width + p] = laneDispatch(lanes[i], panels[p].hashes,
                                                  panels[p].rows, incidences);
        }
    }
    bool changed = false;
    for (unsigned round = 0; round < 3; ++round) {
        bool moved = false;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const size_t p = owners[i];
            size_t bestPanel = p;
            size_t partner = lanes.size();
            double bestGain = 1e-6;
            int64_t bestDelta = 0;
            for (size_t q = 0; q < width; ++q) {
                if (q == p || widths[q] >= 64 || widths[p] == 1) continue;
                const int64_t delta = (int(panels[q].hashes) - int(panels[p].hashes)) *
                                      int64_t(lanes[i].words);
                const double gain = dispatch[i * width + p] - dispatch[i * width + q];
                if (gain > bestGain && writes + delta <= limit) {
                    bestGain = gain;
                    bestDelta = delta;
                    bestPanel = q;
                }
            }
            for (size_t j = i + 1; j < lanes.size(); ++j) {
                const size_t q = owners[j];
                if (q == p) continue;
                const int64_t delta = (int(panels[q].hashes) - int(panels[p].hashes)) *
                                      (int64_t(lanes[i].words) - lanes[j].words);
                const double gain = dispatch[i * width + p] - dispatch[i * width + q] +
                                    dispatch[j * width + q] - dispatch[j * width + p];
                if (gain > bestGain && writes + delta <= limit) {
                    bestGain = gain;
                    bestDelta = delta;
                    bestPanel = q;
                    partner = j;
                }
            }
            if (bestPanel == p) continue;
            writes += bestDelta;
            owners[i] = bestPanel;
            if (partner < lanes.size()) {
                owners[partner] = p;
            } else {
                --widths[p];
                ++widths[bestPanel];
            }
            moved = true;
        }
        if (!moved) break;
        changed = true;
    }
    if (!changed) return false;
    for (auto& panel : panels) panel.lanes.clear();
    for (size_t i = 0; i < lanes.size(); ++i) panels[owners[i]].lanes.push_back(lanes[i]);
    return true;
}

Layout materialize(const Bins& bins, const std::vector<CoverNode>& tree,
                   const std::vector<PanelPlan>& plans, const std::vector<Lane>& fixed = {}) {
    std::vector<uint8_t> retained(tree.size());
    for (const auto& panel : plans) {
        for (const auto& lane : panel.lanes) {
            if (size_t(lane.node) < tree.size()) retained[lane.node] = 1;
        }
    }

    Layout result;
    for (const auto& plan : plans) {
        Panel panel{plan.rows, plan.hashes, {}};
        for (const auto& description : plan.lanes) {
            const int i = description.node;
            if (size_t(i) >= tree.size()) {
                panel.lanes.push_back(fixed[i - tree.size()]);
                continue;
            }
            Lane lane{tree[i].labels, {}};
            const Keys& common = size_t(i) < bins.size() ? bins[i] : tree[i].common;
            int ancestor = tree[i].parent;
            while (ancestor >= 0 && !retained[ancestor]) ancestor = tree[ancestor].parent;
            if (ancestor < 0) {
                lane.words = common;
            } else {
                lane.words.reserve(description.words);
                const Keys& alreadyOwned = tree[ancestor].common;
                std::set_difference(common.begin(), common.end(),
                                    alreadyOwned.begin(), alreadyOwned.end(),
                                    std::back_inserter(lane.words));
            }
            panel.lanes.push_back(std::move(lane));
        }
        result.push_back(std::move(panel));
    }
    return result;
}

// Within a small cohort, count the words supported by every subset of
// labels. A superset sum computes these intersection sizes from the observed
// support masks, so several overlapping groups can share distinct words.
void factorCohort(const Keys& labels, Bins& residual, std::vector<Lane>& fixed,
                  std::vector<unsigned>& fanout, unsigned maxFanout,
                  size_t& slots, std::vector<unsigned>& support) {
    const unsigned count = labels.size();
    if (count < 2) return;
    const unsigned subsets = 1U << count;
    Keys words;
    for (unsigned i = 0; i < count; ++i) {
        for (Key key : residual[labels[i]]) {
            if (!support[key]) words.push_back(key);
            support[key] |= 1U << i;
        }
    }
    const size_t minimum = std::max<size_t>(4, words.size() / (count * 50));
    std::vector<unsigned> overlap(subsets);
    while (slots >= 2) {
        unsigned available = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (fanout[labels[i]] < maxFanout) available |= 1U << i;
        }
        if (std::popcount(available) < 2) break;
        std::fill(overlap.begin(), overlap.end(), 0);
        for (Key key : words) ++overlap[support[key]];
        for (unsigned bit = 1; bit < subsets; bit <<= 1) {
            for (unsigned start = 0; start < subsets; start += 2 * bit) {
                for (unsigned i = 0; i < bit; ++i) {
                    overlap[start + i] += overlap[start + bit + i];
                }
            }
        }

        bool changed = false;
        while (slots >= 2) {
            unsigned best = 0;
            double benefit = 0;
            for (unsigned set = available; set; set = (set - 1) & available) {
                const unsigned size = std::popcount(set);
                if (size < 2 || size > slots || overlap[set] < minimum) continue;
                const double value = double(overlap[set]) * (size - 1) / std::sqrt(size);
                if (value > benefit) {
                    benefit = value;
                    best = set;
                }
            }
            if (!best) break;
            Lane lane;
            for (unsigned member = best; member; member &= member - 1) {
                const Key label = labels[std::countr_zero(member)];
                lane.labels.push_back(label);
                ++fanout[label];
            }
            lane.words.reserve(overlap[best]);
            for (Key key : words) {
                if ((support[key] & best) == best) {
                    lane.words.push_back(key);
                    support[key] ^= best;
                }
            }
            std::sort(lane.words.begin(), lane.words.end());
            slots -= lane.labels.size();
            fixed.push_back(std::move(lane));
            available &= ~best;
            changed = true;
        }
        if (!changed) break;
    }

    for (unsigned i = 0; i < count; ++i) {
        Keys& keys = residual[labels[i]];
        const unsigned bit = 1U << i;
        keys.erase(std::remove_if(keys.begin(), keys.end(), [&](Key key) {
            return !(support[key] & bit);
        }), keys.end());
    }
    for (Key key : words) support[key] = 0;
}

std::vector<Keys> cohorts(const std::vector<CoverNode>& tree, unsigned capacity) {
    std::vector<Keys> groups;
    auto visit = [&](auto&& self, int node) -> void {
        const auto& current = tree[node];
        if (current.labels.size() <= capacity) {
            if (groups.empty() || groups.back().size() + current.labels.size() > capacity) {
                groups.push_back({});
            }
            groups.back().insert(groups.back().end(), current.labels.begin(), current.labels.end());
            return;
        }
        self(self, current.left);
        self(self, current.right);
    };
    visit(visit, tree.size() - 1);
    return groups;
}

struct CoverParts {
    Bins residual;
    std::vector<Lane> shared;
};

CoverParts splitCover(Layout layout, size_t bins) {
    CoverParts cover{Bins(bins), {}};
    for (auto& panel : layout) {
        for (auto& lane : panel.lanes) {
            if (lane.labels.size() == 1) {
                cover.residual[lane.labels.front()] = std::move(lane.words);
            } else {
                cover.shared.push_back(std::move(lane));
            }
        }
    }
    return cover;
}

// The same shared domain can occur in different branches of the hierarchy.
// Rank recurring support sets from a deterministic word sample, then take
// their exact intersections from the still-unassigned incidences.
bool factorSupportGroups(CoverParts& cover) {
    struct Pattern {
        uint64_t signature;
        Key example;
    };
    struct Group {
        double gain;
        Key example;
    };
    const size_t bins = cover.residual.size();
    std::vector<uint64_t> signature(wordCount);
    std::vector<uint16_t> labels(wordCount);
    for (size_t b = 0; b < bins; ++b) {
        const uint64_t hash = layoutHash(b);
        for (Key key : cover.residual[b]) {
            signature[key] ^= hash;
            ++labels[key];
        }
    }
    const size_t distinct = std::count_if(labels.begin(), labels.end(), [](uint16_t count) {
        return count >= 2;
    });
    constexpr size_t sampleSize = 131072;
    const uint64_t threshold = distinct <= sampleSize ? std::numeric_limits<uint64_t>::max() :
        std::numeric_limits<uint64_t>::max() / distinct * sampleSize;
    std::vector<Pattern> sampled;
    sampled.reserve(std::min(distinct, sampleSize));
    for (Key key = 0; key < wordCount; ++key) {
        if (labels[key] >= 2 && layoutHash(key + wordCount) <= threshold) {
            sampled.push_back({signature[key], key});
        }
    }
    std::sort(sampled.begin(), sampled.end(), [](const Pattern& a, const Pattern& b) {
        if (a.signature != b.signature) return a.signature < b.signature;
        return a.example < b.example;
    });

    std::vector<Group> groups;
    for (size_t first = 0; first < sampled.size(); ) {
        size_t end = first + 1;
        while (end < sampled.size() && sampled[end].signature == sampled[first].signature) ++end;
        const Key key = sampled[first].example;
        const unsigned n = labels[key];
        if (end - first >= 8) {
            groups.push_back({double(end - first) * (n - 1) / std::sqrt(n), key});
        }
        first = end;
    }
    std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        return a.example < b.example;
    });

    // Resolve each sampled support set before changing any residual set.
    std::vector<Keys> candidates;
    for (size_t i = 0; i < std::min(groups.size(), 3 * bins); ++i) {
        Keys group;
        for (size_t b = 0; b < bins; ++b) {
            const Keys& keys = cover.residual[b];
            if (std::binary_search(keys.begin(), keys.end(), groups[i].example)) group.push_back(b);
        }
        candidates.push_back(std::move(group));
    }

    std::vector<unsigned> fanout(bins, 1);
    size_t used = bins;
    for (const auto& lane : cover.shared) {
        used += lane.labels.size();
        for (Key label : lane.labels) ++fanout[label];
    }
    const size_t allowance = 3 * bins;
    bool changed = false;
    for (auto& group : candidates) {
        group.erase(std::remove_if(group.begin(), group.end(), [&](Key label) {
            return fanout[label] >= 4 || cover.residual[label].empty();
        }), group.end());
        if (group.size() < 2 || used + group.size() > allowance) continue;
        const auto smallest = std::min_element(group.begin(), group.end(), [&](Key a, Key b) {
            return cover.residual[a].size() < cover.residual[b].size();
        });
        Keys words = cover.residual[*smallest];
        const size_t minimum = std::max<size_t>(8, words.size() / 22);
        Keys intersection;
        for (Key label : group) {
            if (label == *smallest) continue;
            const auto& keys = cover.residual[label];
            std::set_intersection(words.begin(), words.end(), keys.begin(), keys.end(),
                                  std::back_inserter(intersection));
            words.swap(intersection);
            intersection.clear();
            if (words.size() < minimum) break;
        }
        if (words.size() < minimum) continue;
        for (Key label : group) {
            auto& keys = cover.residual[label];
            auto removed = words.begin();
            auto dest = keys.begin();
            for (Key key : keys) {
                if (removed != words.end() && *removed == key) ++removed;
                else *dest++ = key;
            }
            keys.erase(dest, keys.end());
            ++fanout[label];
        }
        used += group.size();
        cover.shared.push_back({std::move(group), std::move(words)});
        changed = true;
    }
    return changed;
}

size_t countWords(const std::vector<LaneSize>& lanes) {
    return std::accumulate(lanes.begin(), lanes.end(), size_t{0},
        [](size_t n, const LaneSize& lane) { return n + lane.words; });
}

LayoutPlan choosePanels(const Bins& bins, const std::vector<CoverNode>& tree,
                       const std::vector<Lane>& fixed, size_t incidences,
                       double incumbent) {
    const size_t binCount = bins.size();
    size_t fixedLabels = 0;
    for (const auto& lane : fixed) fixedLabels += lane.labels.size();
    LayoutPlan best;
    for (const Budget& budget : {lean, economical, standard, extended, maximum}) {
        if (budget.storage > standard.storage && best.dispatch < 0.18) {
            continue;
        }
        LayoutPlan local;
        TreeCut cut(tree, bins);
        const std::array targets{budget.fanout, 4450U, 4050U, 3600U};
        size_t previousLabels = size_t(-1);
        for (const unsigned fanout : targets) {
            while ((fixedLabels + cut.labelCount) * 1000 > fanout * binCount && cut.prune()) {}
            if (cut.labelCount == previousLabels) continue;
            previousLabels = cut.labelCount;
            if ((fixedLabels + cut.labelCount) * 1000 > budget.fanout * binCount) continue;
            auto lanes = cut.lanes();
            for (size_t i = 0; i < fixed.size(); ++i) {
                lanes.push_back({int(tree.size() + i), unsigned(fixed[i].labels.size()),
                                 unsigned(fixed[i].words.size())});
            }
            const size_t words = countWords(lanes);
            if (words * 1000 > incidences * budget.writes) continue;
            for (double weighting : {0.0, 0.35, 0.7, -0.35}) {
                const auto ordered = orderLanes(lanes, weighting);
                for (unsigned firstWidth : {64U, 48U, 32U, 16U, 8U}) {
                    if (firstWidth != 64 && lanes.size() <= firstWidth) continue;
                    auto panels = packLanes(ordered, firstWidth);
                    auto candidate = sizeLayout(std::move(panels), fixedLabels + cut.labelCount,
                        lanes.size(), words, binCount, incidences, budget, false);
                    if (candidate.cost < local.cost) local = std::move(candidate);
                }
            }
        }
        if (!local.panels.empty() && local.cost < std::min(incumbent, best.cost) + 0.04) {
            size_t labels = 0, lanes = 0, words = 0;
            for (const auto& panel : local.panels) {
                for (const auto& lane : panel.lanes) {
                    labels += lane.labels;
                    words += lane.words;
                    ++lanes;
                }
            }
            auto refined = sizeLayout(local.panels, labels, lanes, words, binCount, incidences,
                                      budget, true);
            if (refined.cost < local.cost) local = std::move(refined);
            for (unsigned round = 0; round < 3; ++round) {
                auto panels = local.panels;
                if (!exchangeLanes(panels, incidences, budget)) break;
                auto improved = sizeLayout(panels, labels, lanes, words, binCount, incidences,
                                           budget, true);
                if (improved.cost >= local.cost) break;
                local = std::move(improved);
            }
        }
        if (local.cost < best.cost) best = std::move(local);
    }
    return best;
}

void trySplitLanes(Layout& layout, LayoutPlan& best, size_t bins, size_t incidences) {
    struct SplitCandidate {
        int lane;
        double priority;
    };

    std::vector<const Lane*> source;
    std::vector<LaneSize> original;
    std::vector<SplitCandidate> candidates;
    size_t labels = 0;
    for (const auto& panel : layout) {
        for (const auto& lane : panel.lanes) {
            const int id = source.size();
            const unsigned size = lane.words.size();
            const unsigned fanout = lane.labels.size();
            source.push_back(&lane);
            labels += fanout;
            original.push_back({id, fanout, size});
            if (size < 32 || size * bins < incidences / 6) continue;
            const double perLabel = laneDispatch(original.back(), panel.hashes, panel.rows,
                                                 incidences) / fanout;
            candidates.push_back({id, perLabel});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.lane < b.lane;
    });

    LayoutPlan winner;
    for (const Budget& budget : {lean, economical, standard, extended, maximum}) {
        const size_t allowance = bins * budget.fanout / 1000;
        if (labels >= allowance) continue;
        struct Split {
            unsigned parts;
            unsigned percent;
        };
        for (const auto split : {Split{2, 50}, Split{2, 35}, Split{2, 25}, Split{3, 0}, Split{4, 0}}) {
            for (size_t laneLimit : {std::max<size_t>(1, bins / 4), bins / 2, bins}) {
                auto lanes = original;
                size_t expandedLabels = labels;
                size_t splitLanes = 0;
                for (const auto& candidate : candidates) {
                    if (splitLanes >= laneLimit) break;
                    auto& lane = lanes[candidate.lane];
                    const size_t extra = lane.labels * (split.parts - 1);
                    if (expandedLabels + extra > allowance) continue;
                    const unsigned chunk = split.percent ? lane.words * split.percent / 100 :
                                                          lane.words / split.parts;
                    lane.words -= chunk * (split.parts - 1);
                    unsigned offset = lane.words;
                    const int node = lane.node;
                    const unsigned labelCount = lane.labels;
                    for (unsigned i = 1; i < split.parts; ++i) {
                        lanes.push_back({node, labelCount, chunk, offset});
                        offset += chunk;
                    }
                    expandedLabels += extra;
                    ++splitLanes;
                }
                if (lanes.size() == original.size()) continue;
                const size_t words = countWords(lanes);
                for (double weighting : {0.0, 0.4, 0.75}) {
                    const auto ordered = orderLanes(lanes, weighting);
                    for (unsigned firstWidth : {64U, 40U, 20U}) {
                        if (firstWidth != 64 && lanes.size() <= firstWidth) continue;
                        auto panels = packLanes(ordered, firstWidth);
                        auto plan = sizeLayout(std::move(panels), expandedLabels, lanes.size(),
                                               words, bins, incidences, budget, false);
                        if (plan.cost < winner.cost && plan.cost < best.cost) winner = std::move(plan);
                    }
                }
            }
        }
    }

    if (winner.panels.empty()) return;
    Layout refined;
    for (const auto& plan : winner.panels) {
        Panel panel{plan.rows, plan.hashes, {}};
        for (const auto& lane : plan.lanes) {
            const Lane& old = *source[lane.node];
            auto first = old.words.begin() + lane.offset;
            panel.lanes.push_back({old.labels, {first, first + lane.words}});
        }
        refined.push_back(std::move(panel));
    }
    layout = std::move(refined);
    best = std::move(winner);
}

} // namespace

Layout HIBF::partition(const Bins& bins) {
    const size_t binCount = bins.size();
    const size_t incidences = std::accumulate(bins.begin(), bins.end(), size_t{0},
        [](size_t n, const Keys& words) { return n + words.size(); });

    // Use the same sample for each clustering metric. It only guides the
    // search: intersections and the eventual cover use the full key sets.
    const Sketches sketches = sampleBins(bins);
    LayoutPlan best;
    Layout result;
    std::vector<CoverNode> firstTree;
    for (int method = 0; method < 4; ++method) {
        auto tree = makeTree(bins, sketches, method);
        auto candidate = choosePanels(bins, tree, {}, incidences, best.cost);
        if (candidate.cost < best.cost) {
            result = materialize(bins, tree, candidate.panels);
            best = std::move(candidate);
        }
        if (method == 0) firstTree = std::move(tree);
    }

    auto tryRefinement = [&](const CoverParts& cover, const std::vector<int>& methods) {
        const auto& residual = cover.residual;
        if (std::none_of(residual.begin(), residual.end(), [](const auto& words) {
            return !words.empty();
        })) return;
        const auto remaining = sampleBins(residual);
        for (int method : methods) {
            auto tree = makeTree(residual, remaining, method);
            auto candidate = choosePanels(residual, tree, cover.shared, incidences, best.cost);
            if (candidate.cost < best.cost) {
                result = materialize(residual, tree, candidate.panels, cover.shared);
                best = std::move(candidate);
            }
        }
    };

    // A second pass can factor words shared by a different set of collections
    // after the first hierarchy has assigned the dominant shared domains.
    if (best.dispatch > 0.15) {
        TreeCut cut(firstTree, bins);
        for (unsigned fanout : {3400U, 2700U}) {
            while (cut.labelCount * 1000 > fanout * binCount && cut.prune()) {}
            auto panels = packLanes(orderLanes(cut.lanes(), 0), 64);
            auto cover = splitCover(materialize(bins, firstTree, panels), binCount);
            if (!cover.shared.empty()) tryRefinement(cover, {0, 2});
        }
    }

    if (best.dispatch > 0.18 && binCount >= 32) {
        TreeCut cut(firstTree, bins);
        for (unsigned startFanout : {2250U, 1700U}) {
            while (cut.labelCount * 1000 > startFanout * binCount && cut.prune()) {}
            auto panels = packLanes(orderLanes(cut.lanes(), 0), 64);
            const auto base = splitCover(materialize(bins, firstTree, panels), binCount);
            for (unsigned width : {16U, 12U}) {
                auto cover = base;
                std::vector<unsigned> fanout(binCount, 1);
                std::vector<unsigned> support(wordCount);
                for (const auto& lane : cover.shared) {
                    for (Key label : lane.labels) ++fanout[label];
                }
                const size_t used = std::accumulate(fanout.begin(), fanout.end(), size_t{0});
                const size_t allowance = 4400 * binCount / 1000;
                size_t slots = allowance > used ? allowance - used : 0;
                for (const auto& labels : cohorts(firstTree, width)) {
                    factorCohort(labels, cover.residual, cover.shared, fanout, 5, slots, support);
                }
                if (cover.shared.size() > base.shared.size()) tryRefinement(cover, {0});
            }
        }
    }

    if (best.dispatch > 0.19 && binCount >= 32) {
        CoverParts cover{bins, {}};
        if (factorSupportGroups(cover)) tryRefinement(cover, {0, 2});
    }

    if (!result.empty() && best.dispatch > 0.10) {
        trySplitLanes(result, best, binCount, incidences);
    }

    if (result.empty()) {
        // Some inputs cannot meet the scoring ratios. Keep the layout within
        // the absolute storage cap and preserve its exact reference cover.
        TreeCut cut(firstTree, bins);
        while (cut.labelCount > 4 * binCount && cut.prune()) {}
        auto lanes = cut.lanes();
        auto panels = packLanes(orderLanes(lanes, 0), 64);
        const size_t available = (800000000 - 64 * lanes.size() - 16 * cut.labelCount) / 64;
        size_t needed = 0;
        for (auto& panel : panels) {
            panel.hashes = 2;
            const size_t largest = panel.lanes.front().words;
            panel.rows = std::min<size_t>(2000000, 5 * largest);
            needed += panel.rows;
        }
        if (needed > available) {
            for (auto& panel : panels) {
                panel.rows = std::max<size_t>(1, panel.rows * available / needed);
            }
        }
        result = materialize(bins, firstTree, panels);
    }
    return result;
}

void HIBF::multiIndexing(const Bins& bins, const Layout& panels,
                         const std::vector<Query>& queries) {
    const size_t binCount = bins.size();
    const size_t stride = (binCount + 63) / 64;
    Keys observed;
    std::vector<int> observedIndex(wordCount, -1);
    for (const auto& query : queries) {
        for (Key key : query.words) {
            if (observedIndex[key] >= 0) continue;
            observedIndex[key] = observed.size();
            observed.push_back(key);
        }
    }

    std::vector<uint64_t> approximate(observed.size() * stride);
    for (const auto& panel : panels) {
        auto filter = buildSingleIBF(panel);
        std::vector<uint64_t> masks(panel.lanes.size() * stride);
        for (size_t lane = 0; lane < panel.lanes.size(); ++lane) {
            for (Key label : panel.lanes[lane].labels) {
                masks[lane * stride + label / 64] |= 1ULL << (label % 64);
            }
        }
        for (size_t i = 0; i < observed.size(); ++i) {
            uint64_t* evidence = approximate.data() + i * stride;
            uint64_t firing = filter.probe(observed[i]);
            while (firing) {
                const unsigned lane = std::countr_zero(firing);
                firing &= firing - 1;
                if (panel.lanes[lane].labels.size() < stride) {
                    for (Key label : panel.lanes[lane].labels) {
                        evidence[label / 64] |= 1ULL << (label % 64);
                    }
                } else {
                    const uint64_t* mask = masks.data() + lane * stride;
                    for (size_t j = 0; j < stride; ++j) evidence[j] |= mask[j];
                }
            }
        }
    }

    std::vector<uint64_t> exact(observed.size() * stride);
    for (size_t b = 0; b < binCount; ++b) {
        for (Key key : bins[b]) {
            const int i = observedIndex[key];
            if (i >= 0) exact[i * stride + b / 64] |= 1ULL << (b % 64);
        }
    }

    std::vector<unsigned> columnSums(binCount);
    std::vector<unsigned> rowSums;
    std::vector<unsigned> counts(binCount);
    for (const auto& query : queries) {
        std::fill(counts.begin(), counts.end(), 0);
        std::array<size_t, 28> positions;
        size_t position = 0;
        for (Key key : query.words) {
            const size_t offset = observedIndex[key] * stride;
            positions[position++] = offset;
            for (size_t j = 0; j < stride; ++j) {
                uint64_t evidence = approximate[offset + j];
                while (evidence) {
                    ++counts[j * 64 + std::countr_zero(evidence)];
                    evidence &= evidence - 1;
                }
            }
        }

        const unsigned target = query.percent * query.words.size();
        unsigned calls = 0;
        for (size_t b = 0; b < binCount; ++b) {
            bool assigned = false;
            if (100 * counts[b] >= target) {
                unsigned confirmed = 0;
                for (size_t i = 0; i < position; ++i) {
                    confirmed += (exact[positions[i] + b / 64] >> (b % 64)) & 1;
                }
                assigned = 100 * confirmed >= target;
            }
            put32(counts[b] + 256 * assigned);
            calls += assigned;
            columnSums[b] += assigned;
        }
        rowSums.push_back(calls);
    }

    for (unsigned total : rowSums) put32(total);
    for (unsigned total : columnSums) put32(total);
}
