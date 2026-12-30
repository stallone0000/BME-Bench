#include "kernel.hpp"
#include "sequence_utils.hpp"
#include "sketch.hpp"
#include "sketch_value.hpp"
#include "alignment_utils.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <stdexcept>

namespace panel {
using KeyValue = std::pair<uint64_t,uint64_t>;
using Hits = std::unordered_map<uint64_t,std::vector<uint64_t>>;

std::vector<KeyValue> minimizers(const std::string& s, int id) {
    std::vector<KeyValue> v;
    SketchCache<KeyValue> cache;
    sketch(v, cache, s, 5, 11, id, true);
    push_last_sketch(v, cache, -1, 11);
    return v;
}

void anchor(const Hits& index, const std::vector<std::string>& paths, const End& read,
            std::vector<Candidate>& candidates, bool right) {
    std::vector<std::vector<int>> offsets(paths.size());
    for (auto [key, q] : minimizers(read.bases, 0)) {
        auto it = index.find(key);
        if (it == index.end()) continue;
        for (auto v : it->second)
            if (sketch_value_strand(q) == sketch_value_strand(v))
                offsets[sketch_value_rid(v)].push_back(sketch_value_pos(v)-sketch_value_pos(q));
    }
    for (size_t i=0; i<paths.size(); ++i) {
        auto& v = offsets[i];
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        int best=0, d=0, count=0, prev=0;
        for (int x : v) {
            count = x==prev ? count+1 : 1;
            if (count>best) { best=count; d=x; }
            prev=x;
        }
        int a=std::max(0,d-8), b=std::min(int(paths[i].size()), d+int(read.bases.size())+8);
        Window w{a, d, std::string_view(paths[i]).substr(a,b-a)};
        (right ? candidates[i].right : candidates[i].left) = w;
    }
}

void emit(const Matrix& m, size_t rows, size_t width) {
    if (m.size()!=rows) throw std::runtime_error("rows");
    for (auto& r : m) {
        if (r.size()!=width) throw std::runtime_error("width");
        for (double x : r) std::cout << x << ' ';
        std::cout << '\n';
    }
}
void run() {
    Family f;
    int n;
    Library lib;
    std::cin >> f.loci >> f.h >> n >> lib.mean >> lib.sd >> lib.gap;
    int k=f.loci*f.h;
    f.frequency.resize(k);
    std::vector<std::string> paths(k);
    Hits index;
    for (int j=0;j<k;++j) {
        std::cin >> f.frequency[j] >> paths[j];
        for (auto [key,v] : minimizers(paths[j], j)) index[key].push_back(v);
    }
    for (int i=0;i<n;) {
        Partition p;
        p.begin=i;
        std::cin >> p.count >> p.collision;
        p.capture.resize(k);
        p.switch_prob.resize(p.count-1);
        for (auto& x:p.capture) std::cin >> x;
        for (auto& x:p.switch_prob) std::cin >> x;
        i+=p.count;
        f.partitions.push_back(std::move(p));
    }
    for (int i=0;i<n;++i) {
        int who;
        End a,b;
        std::cin >> who >> a.bases >> a.quality >> b.bases >> b.quality;
        b.bases=get_reverse_complement(b.bases);
        std::reverse(b.quality.begin(),b.quality.end());
        std::vector<Candidate> hits(k);
        for (int j=0;j<k;++j) hits[j].length=paths[j].size();
        anchor(index,paths,a,hits,false);
        anchor(index,paths,b,hits,true);
        auto scores=extend(lib,a,b,hits);
        if (int(scores.size())!=k) throw std::runtime_error("score count");
        double z=log_sum(scores);
        for (double& x : scores) {
            if (!std::isfinite(x) || std::abs(x)>1e6) throw std::runtime_error("score range");
            x=std::exp(x-z);
        }
        f.evidence.push_back(std::move(scores));
        f.member.push_back(who);
    }
    auto calls=resolve(f);
    emit(calls.origin,n,k);
    emit(calls.copies,4,k);
}
}
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cin.exceptions(std::ios::failbit|std::ios::badbit);
    std::cout << std::setprecision(15);
    int count;
    std::cin >> count;
    while (count--) panel::run();
}
