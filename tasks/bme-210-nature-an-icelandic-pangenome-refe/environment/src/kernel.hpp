#pragma once
#include <string_view>
#include <string>
#include <vector>

namespace panel {
using Row = std::vector<double>;
using Matrix = std::vector<Row>;

struct Library {
    double mean, sd, gap;
};
struct End {
    std::string bases, quality;
};
struct Window {
    int start;                 // coordinate of first stored base
    int diagonal;              // nominated start on path
    std::string_view bases;    // empty when no anchor
};
struct Candidate {
    Window left, right;
    int length;                // entire spelled path
};
struct Family {
    int loci, h;
    Row frequency;
    std::vector<int> member;  // one per fragment
    Matrix evidence;          // fragment x path
};
struct Calls {
    Matrix origin;            // fragment x path
    Matrix copies;            // four rows x path
};

Row extend(const Library&, const End&, const End&, const std::vector<Candidate>&);
Calls resolve(const Family&);
}
