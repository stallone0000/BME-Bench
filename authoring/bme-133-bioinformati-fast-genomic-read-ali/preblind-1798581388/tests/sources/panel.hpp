#pragma once
#include <array>
#include <vector>
#include <string>
#include <cstdint>
#include <cmath>
#include <utility>
using namespace std;

constexpr int BAND=8;
struct Read { string bases, qual; };
struct Library {
    int span;                 // reference bases at each end
    double mean, sd, mix;     // insert bp and probability of state 1
    double conv[2], open[2];  // conversion and gap parameters
};
struct Fragment { string dna; double abundance; };
struct Panel { Library lib; vector<Fragment> frag; };
struct Pair { Read end[2]; }; // second already reverse complemented
struct Locus {
    int id;                   // 2 * fragment index + strand
    double prior;
    string ref[2];
};
struct Batch {
    Panel panel;
    vector<Pair> reads;
    vector<vector<Locus>> candidates;
};

using Weights = array<double,2>;
struct Row { string ops; Weights value; };
struct Extension { vector<Row> rows; Weights total{}; };
struct Hit { Locus locus; Extension ext[2]; };
struct Pick { int hit, left, right; };

void mb_anchor(Batch&);
double insert_prior(const Library&, int length, bool rev);
bool load_batch(Batch&);
Extension mb_extend(const Library&, const Read&, const string& ref);
vector<Pick> mb_pair(const Library&, const vector<Hit>&);
