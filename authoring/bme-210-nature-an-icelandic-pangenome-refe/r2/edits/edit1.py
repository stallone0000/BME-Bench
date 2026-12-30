p='src/sequence_utils.cpp'
s=open(p).read().replace('#include <limits>\n','')
s=s.replace('    if (first > end) return out;','    if (last < 0) return out;\n    if (first > end) {\n        first = 0;\n        end = last;\n    }')
i=s.index('double log_tail(')
s=s[:i]+'''double collect_placements(const OrientedRead& read, const std::vector<Candidate>& candidates,
                          bool reverse, double gap, std::array<Placements, 18>& hits) {
    double best = 0;
    auto window = [reverse](const Candidate& candidate) {
        return reverse ? candidate.right : candidate.left;
    };
    for (std::size_t j = 0; j < candidates.size(); ++j) {
        const auto& candidate = candidates[j];
        Window w = window(candidate);
        std::size_t same = 0;
        for (; same < j; ++same) {
            Window previous = window(candidates[same]);
            if (w.diagonal - w.start == previous.diagonal - previous.start &&
                w.bases == previous.bases) break;
        }
        if (same == j) {
            hits[j] = placements(read, w, candidate.length, reverse, gap);
        } else {
            hits[j] = hits[same];
            int shift = w.start - window(candidates[same]).start;
            if (reverse) shift = candidate.length - candidates[same].length - shift;
            for (int i = 0; i < hits[j].count; ++i) hits[j].entries[i].start += shift;
        }
        best = std::max(best, hits[j].best);
    }
    return std::max(best, 1e-300);
}

'''+s[i:]
i=s.index('    double best_left = 0, best_right = 0;')
j=s.index('    SpanWeights spans',i)
s=s[:i]+'''    double best_left = collect_placements(read1, candidates, false, lib.gap, left_hits);
    double best_right = collect_placements(read2, candidates, true, lib.gap, right_hits);
'''+s[j:]
open(p,'w').write(s)
p='src/alignment_utils.cpp'
s=open(p).read()
s=s.replace('struct Terms {','// Conditional on dosage, the single-template and doublet numerators\n// are linear and quadratic in copy counts, respectively.\nstruct Terms {')
s=s.replace('    Row conditional(int locus,', '    // A fractional dosage for the other loci supplies a proposal for this block.\n    Row conditional(int locus,')
s=s.replace('    int grid_size = 1;\n    constexpr int sample_count = 256;', '''    // Sum the most diffuse locus for every context. Enumerate compact context
    // grids and use a low-discrepancy product proposal for larger ones.
    int grid_size = 1;
    constexpr int sample_count = 512;
    int grid_limit = model.loci == 2 ? model.h * model.h * model.h * model.h : sample_count;''')
s=s.replace('std::min(sample_count + 1, grid_size * head)', 'std::min(grid_limit + 1, grid_size * head)')
s=s.replace('if (grid_size <= sample_count)', 'if (grid_size <= grid_limit)')
open(p,'w').write(s)