#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int MaxClones = 30;
constexpr int MaxSites = 7;
constexpr int MaxEdges = 57;
constexpr int Impossible = 1000;

struct Search {
    int n, k;
    const int* parent;
    const int* witnesses;
    std::vector<int> children[MaxClones];
    std::vector<int> order;
    int descendants[MaxClones]{};
    int cost[MaxClones][MaxSites]{};
    int best[MaxClones][MaxSites]{};
    int edge_route[MaxClones]{};
    uint8_t labels[MaxClones]{};
    int front[MaxSites + 1][MaxEdges + 1];
    int limit[MaxSites + 1][MaxEdges + 1];
    int allowed = 0;
    int source_count = 0;
    bool collect = false;
    int capacity;
    std::vector<uint8_t> result;

    Search(int n, int k, const int* parent, const int* witnesses, int capacity)
        : n(n), k(k), parent(parent), witnesses(witnesses), capacity(capacity) {
        for (int i = 0; i < n; ++i) {
            descendants[i] = witnesses[i];
            edge_route[i] = -1;
            if (i) children[parent[i]].push_back(i);
        }
        for (int i = n - 1; i > 0; --i) descendants[parent[i]] |= descendants[i];
        make_order(0);
        for (auto& row : front) std::fill(std::begin(row), std::end(row), Impossible);
        update_limits();
    }

    void make_order(int node) {
        order.push_back(node);
        auto& branches = children[node];
        std::stable_sort(branches.begin(), branches.end(), [&](int a, int b) {
            return std::popcount(unsigned(descendants[a])) > std::popcount(unsigned(descendants[b]));
        });
        for (int child : branches) make_order(child);
    }

    // A prefix minimum bounds migrations for every partial (c, s) score.
    // Discovery needs a strict improvement; collection keeps exact ties.
    void update_limits() {
        int prefix[MaxSites + 1][MaxEdges + 1];
        for (int s = 1; s <= k; ++s) {
            for (int c = 0; c <= MaxEdges; ++c) {
                int smaller = Impossible;
                if (s > 1) smaller = std::min(smaller, prefix[s - 1][c]);
                if (c) smaller = std::min(smaller, prefix[s][c - 1]);
                prefix[s][c] = std::min(front[s][c], smaller);
                limit[s][c] = std::min(front[s][c] - !collect, smaller - 1);
            }
        }
    }

    // Sankoff costs give an exact migration lower bound when outgoing
    // migrations are restricted to the sites in this mask.
    void prepare(int mask) {
        allowed = mask;
        source_count = std::popcount(unsigned(mask));
        for (int node = n - 1; node >= 0; --node) {
            for (int site = 0; site < k; ++site) {
                bool can_seed = (mask >> site) & 1;
                int different = witnesses[node] & ~(1 << site);
                int value = can_seed || !different ? std::popcount(unsigned(different)) : Impossible;
                for (int child : children[node]) value += best[child][site];
                cost[node][site] = std::min(value, Impossible);
            }
            int switch_cost = *std::min_element(cost[node], cost[node] + k) + 1;
            for (int site = 0; site < k; ++site) {
                best[node][site] = ((mask >> site) & 1)
                    ? std::min(cost[node][site], switch_cost) : cost[node][site];
            }
        }
    }

    // Any matching ancestors above the nearest one were marked when the
    // nearest one was inserted. Keep marks made in sibling branches too.
    uint32_t mark_earlier(uint32_t marked, int route, int ancestor) const {
        while (ancestor > 0) {
            if (edge_route[ancestor] == route) return marked | (uint32_t{1} << ancestor);
            ancestor = parent[ancestor];
        }
        return marked;
    }

    void visit(int position, int remaining, int migrations, uint64_t routes,
               uint32_t marked, unsigned sources, unsigned destinations) {
        if (collect && result.size() / n > static_cast<unsigned>(capacity)) return;
        // Each site still missing a source or nonprimary destination needs
        // a new route. One route can satisfy one requirement of each kind.
        int need_sources = std::popcount(unsigned(allowed) & ~sources);
        int need_destinations = k - 1 - std::popcount(destinations >> 1);
        int lower_c = std::popcount(routes) + std::popcount(marked)
            + std::max(need_sources, need_destinations);
        if (lower_c > MaxEdges ||
            migrations + std::max({remaining, need_sources, need_destinations}) >
                limit[source_count][lower_c]) return;
        if (position == n) {
            if (sources != unsigned(allowed)) return;
            if (collect) {
                result.insert(result.end(), labels, labels + n);
            } else {
                front[source_count][lower_c] = migrations;
                update_limits();
            }
            return;
        }

        int node = order[position];
        int prev = node ? parent[node] : 0;
        int from = labels[prev];
        int suffix = remaining - (node ? best[node][from] : cost[0][0]);

        // Visit locally minimum-migration choices first, to tighten bounds early.
        std::array<int, MaxSites> choices{};
        int count = 0;
        for (int site = 0; site < (node ? k : 1); ++site) {
            if (site != from && !(allowed & (1 << from))) continue;
            int value = cost[node][site] + (site != from);
            if (value < Impossible && migrations + suffix + value <= limit[source_count][lower_c]) {
                choices[count++] = value * MaxSites + site;
            }
        }
        std::sort(choices.begin(), choices.begin() + count);

        for (int j = 0; j < count; ++j) {
            int site = choices[j] % MaxSites;
            labels[node] = site;
            int diff = witnesses[node] & ~(1 << site);
            bool moved = site != from;
            int added = int(moved) + std::popcount(unsigned(diff));
            int new_remaining = suffix + choices[j] / MaxSites - added;
            uint64_t new_routes = routes;
            uint32_t new_marked = marked;
            unsigned new_sources = sources;
            unsigned new_destinations = destinations;
            edge_route[node] = -1;

            if (moved) {
                int route = from*k + site;
                uint64_t bit = uint64_t{1} << route;
                if (routes & bit) new_marked = mark_earlier(new_marked, route, prev);
                new_routes |= bit;
                new_sources |= 1u << from;
                new_destinations |= 1u << site;
                edge_route[node] = route;
            }
            if (diff) {
                new_sources |= 1u << site;
                new_destinations |= diff;
                uint64_t witness_routes = uint64_t(diff) << (site*k);
                for (uint64_t repeated = witness_routes & new_routes; repeated; repeated &= repeated - 1) {
                    new_marked = mark_earlier(new_marked, std::countr_zero(repeated), node);
                }
                new_routes |= witness_routes;
            }
            visit(position + 1, new_remaining, migrations + added, new_routes,
                  new_marked, new_sources, new_destinations);
        }
    }

    void run() {
        std::vector<int> masks;
        for (int s = 1; s <= k; ++s) {
            for (int mask = 1; mask < (1 << k); mask += 2) {
                if (std::popcount(unsigned(mask)) == s) masks.push_back(mask);
            }
        }
        // Every history leaves the primary and belongs to exactly one mask.
        // First find the score front, then enumerate its labelings.
        for (int pass = 0; pass < 2; ++pass) {
            collect = pass != 0;
            update_limits();
            for (auto mask : masks) {
                prepare(mask);
                if (cost[0][0] < Impossible) visit(0, cost[0][0], 0, 0, 0, 0, 0);
            }
        }
    }
};

}  // namespace

extern "C" int lineage_population(int n, int k, const int* parent, const int* witnesses,
                                  uint8_t* output, int capacity) {
    Search search(n, k, parent, witnesses, capacity);
    search.run();
    int count = search.result.size() / n;
    if (count <= capacity) std::memcpy(output, search.result.data(), search.result.size());
    return count;
}
