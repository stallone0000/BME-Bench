p='src/sequence_utils.cpp'
s=open(p).read().replace('    int cycles;\n    std::array<char', '    int cycles;\n    double background = 1;\n    std::array<char')
s=s.replace('            insertion[i] = 0.25 / correct;', '            insertion[i] = 0.25 / correct;\n            background *= insertion[i];')
s=s.replace('    SpanWeights spans{{}, {}, lib, 2 * read1.cycles + 2};', '''    double rescue_left = std::clamp(read1.background / best_left, 1e-9, 1.);
    double rescue_right = std::clamp(read2.background / best_right, 1e-9, 1.);
    SpanWeights spans{{}, {}, lib, 2 * read1.cycles + 2};''')
s=s.replace('        double single = (a.best / best_left + b.best / best_right) * 0.5;\n        scores[j] = joint + 1e-9 * single / (length - spans.minimum + 1);','''        double single = (a.best / best_left * rescue_right + b.best / best_right * rescue_left) * 0.5;
        scores[j] = joint + single / (length - spans.minimum + 1);''')
open(p,'w').write(s)