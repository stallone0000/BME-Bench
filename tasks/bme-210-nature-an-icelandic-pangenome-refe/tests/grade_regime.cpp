// Strict CONTRACT.md probability-invariant validator and 5-metric scorer.
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool parse_row(const std::string& line, int width, std::vector<double>& vals, std::string& err) {
    vals.clear();
    vals.reserve(width);
    std::istringstream iss(line);
    std::string tok;
    while (iss >> tok) {
        errno = 0;
        char* endp = nullptr;
        double v = std::strtod(tok.c_str(), &endp);
        if (endp != tok.c_str() + tok.size()) {
            err = "invalid float token: " + tok;
            return false;
        }
        // Note: subnormal underflow sets errno==ERANGE with finite v in [0, DBL_MIN];
        // overflow sets HUGE_VAL (infinite), which is rejected by !std::isfinite(v).
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
            err = "value out of [0,1] or non-finite: " + tok;
            return false;
        }
        vals.push_back(v);
    }
    if (static_cast<int>(vals.size()) != width) {
        err = "column count " + std::to_string(vals.size()) + " != expected " + std::to_string(width);
        return false;
    }
    return true;
}

bool next_nonempty_line(std::istream& is, std::string& line) {
    while (std::getline(is, line)) {
        bool any = false;
        for (char c : line) {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { any = true; break; }
        }
        if (any) return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  grade_regime score <truth_file> <output_file>\n"
                  << "  grade_regime boundary <input_file> <output_file>\n";
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "boundary") {
        if (argc < 4) return 2;
        std::ifstream inf(argv[2]);
        std::ifstream outf(argv[3]);
        if (!inf || !outf) {
            std::cout << "{\"ok\": false, \"error\": \"cannot open boundary files\"}\n";
            return 1;
        }
        int n_fam = 0;
        inf >> n_fam;
        std::vector<double> vals;
        std::string line, err;
        int total_rows = 0;
        for (int f = 0; f < n_fam; ++f) {
            int L, H, N;
            double mean, sd, gap;
            inf >> L >> H >> N >> mean >> sd >> gap;
            int K = L * H;
            std::string dummy;
            for (int j = 0; j < K; ++j) { double fq; inf >> fq >> dummy; }
            for (int i = 0; i < N; ++i) { int m; std::string r1, q1, r2, q2; inf >> m >> r1 >> q1 >> r2 >> q2; }

            // Validate N origin rows
            for (int i = 0; i < N; ++i) {
                if (!next_nonempty_line(outf, line)) {
                    std::cout << "{\"ok\": false, \"error\": \"missing origin row in boundary family " << f << "\"}\n";
                    return 1;
                }
                if (!parse_row(line, K, vals, err)) {
                    std::cout << "{\"ok\": false, \"error\": \"boundary fam " << f << " origin " << i << ": " << err << "\"}\n";
                    return 1;
                }
                double s = 0.0;
                for (double x : vals) s += x;
                if (std::abs(s - 1.0) > 1e-6) {
                    std::cout << "{\"ok\": false, \"error\": \"boundary fam " << f << " origin " << i << " sum=" << s << "\"}\n";
                    return 1;
                }
                ++total_rows;
            }
            // Validate 4 copies rows
            for (int r = 0; r < 4; ++r) {
                if (!next_nonempty_line(outf, line)) {
                    std::cout << "{\"ok\": false, \"error\": \"missing copies row in boundary family " << f << "\"}\n";
                    return 1;
                }
                if (!parse_row(line, K, vals, err)) {
                    std::cout << "{\"ok\": false, \"error\": \"boundary fam " << f << " copies " << r << ": " << err << "\"}\n";
                    return 1;
                }
                for (int l = 0; l < L; ++l) {
                    double s = 0.0;
                    for (int h = 0; h < H; ++h) s += vals[l * H + h];
                    if (std::abs(s - 1.0) > 1e-6) {
                        std::cout << "{\"ok\": false, \"error\": \"boundary fam " << f << " copies " << r << " locus " << l << " sum=" << s << "\"}\n";
                        return 1;
                    }
                }
                ++total_rows;
            }
        }
        if (next_nonempty_line(outf, line)) {
            std::cout << "{\"ok\": false, \"error\": \"unexpected extra output rows in boundary suite\"}\n";
            return 1;
        }
        std::cout << "{\"ok\": true, \"families\": " << n_fam << ", \"rows_checked\": " << total_rows << "}\n";
        return 0;
    }

    if (mode != "score" || argc < 4) return 2;
    std::ifstream trf(argv[2]);
    std::ifstream outf(argv[3]);
    if (!trf || !outf) {
        std::cout << "{\"ok\": false, \"error\": \"cannot open truth or output file\"}\n";
        return 1;
    }

    int n_fam = 0;
    trf >> n_fam;

    double loc_sum = 0.0, path_sum = 0.0, minor_sum = 0.0, trans_sum = 0.0, dosage_sum = 0.0;
    long long n_frag = 0, n_minor = 0, n_trans = 0, n_dosage = 0;

    std::vector<double> vals;
    std::string line, err;

    for (int f = 0; f < n_fam; ++f) {
        int L, H, N;
        if (!(trf >> L >> H >> N)) {
            std::cout << "{\"ok\": false, \"error\": \"malformed truth header\"}\n";
            return 1;
        }
        int K = L * H;
        std::vector<int> true_rows[4];
        for (int r = 0; r < 4; ++r) {
            true_rows[r].resize(L);
            for (int l = 0; l < L; ++l) trf >> true_rows[r][l];
        }
        std::vector<int> true_col(N), true_loc(N), is_minor(N);
        for (int i = 0; i < N; ++i) {
            trf >> true_col[i] >> true_loc[i] >> is_minor[i];
        }

        // Origin rows
        for (int i = 0; i < N; ++i) {
            if (!next_nonempty_line(outf, line)) {
                std::cout << "{\"ok\": false, \"error\": \"missing origin row fam=" << f << " i=" << i << "\"}\n";
                return 1;
            }
            if (!parse_row(line, K, vals, err)) {
                std::cout << "{\"ok\": false, \"error\": \"fam=" << f << " origin=" << i << ": " << err << "\"}\n";
                return 1;
            }
            double tot = 0.0;
            for (double x : vals) tot += x;
            if (std::abs(tot - 1.0) > 1e-6) {
                std::cout << "{\"ok\": false, \"error\": \"fam=" << f << " origin=" << i << " sum=" << tot << "\"}\n";
                return 1;
            }

            double q_sq = 0.0;
            double q_b = 0.0;
            for (int l = 0; l < L; ++l) {
                double ql = 0.0;
                for (int h = 0; h < H; ++h) ql += vals[l * H + h];
                q_sq += ql * ql;
                if (l == true_loc[i]) q_b = ql;
            }
            loc_sum += (1.0 - 2.0 * q_b + q_sq);

            double p_j = vals[true_col[i]];
            double p_err = -std::log(std::max(1e-6, p_j));
            path_sum += p_err;
            ++n_frag;
            if (is_minor[i]) {
                minor_sum += p_err;
                ++n_minor;
            }
        }

        // Copies rows
        std::vector<double> copies[4];
        for (int r = 0; r < 4; ++r) {
            if (!next_nonempty_line(outf, line)) {
                std::cout << "{\"ok\": false, \"error\": \"missing copies row fam=" << f << " r=" << r << "\"}\n";
                return 1;
            }
            if (!parse_row(line, K, copies[r], err)) {
                std::cout << "{\"ok\": false, \"error\": \"fam=" << f << " copies=" << r << ": " << err << "\"}\n";
                return 1;
            }
            for (int l = 0; l < L; ++l) {
                double s = 0.0;
                for (int h = 0; h < H; ++h) s += copies[r][l * H + h];
                if (std::abs(s - 1.0) > 1e-6) {
                    std::cout << "{\"ok\": false, \"error\": \"fam=" << f << " copies=" << r << " locus=" << l << " sum=" << s << "\"}\n";
                    return 1;
                }
            }
        }

        for (int l = 0; l < L; ++l) {
            std::vector<double> e[4];
            for (int r = 0; r < 4; ++r) {
                e[r].resize(H);
                for (int h = 0; h < H; ++h) e[r][h] = copies[r][l * H + h];
                e[r][true_rows[r][l]] -= 1.0;
            }
            for (int r : {0, 2}) {
                double sq = 0.0;
                for (int h = 0; h < H; ++h) sq += e[r][h] * e[r][h];
                trans_sum += sq;
                ++n_trans;
            }
            const int pairs[3][2] = {{0, 1}, {2, 3}, {0, 2}};
            for (int p = 0; p < 3; ++p) {
                int r = pairs[p][0], s = pairs[p][1];
                double sq = 0.0;
                for (int h = 0; h < H; ++h) {
                    double d = e[r][h] + e[s][h];
                    sq += d * d;
                }
                dosage_sum += sq;
                ++n_dosage;
            }
        }
    }

    if (next_nonempty_line(outf, line)) {
        std::cout << "{\"ok\": false, \"error\": \"unexpected extra output rows\"}\n";
        return 1;
    }
    if (n_minor == 0) {
        std::cout << "{\"ok\": false, \"error\": \"zero minor-path observations in regime\"}\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(10)
              << "{\"ok\": true"
              << ", \"loc_sum\": " << loc_sum
              << ", \"path_sum\": " << path_sum
              << ", \"minor_sum\": " << minor_sum
              << ", \"trans_sum\": " << trans_sum
              << ", \"dosage_sum\": " << dosage_sum
              << ", \"n_frag\": " << n_frag
              << ", \"n_minor\": " << n_minor
              << ", \"n_trans\": " << n_trans
              << ", \"n_dosage\": " << n_dosage
              << ", \"Location\": " << (loc_sum / n_frag)
              << ", \"Path\": " << (path_sum / n_frag)
              << ", \"Minor\": " << (minor_sum / n_minor)
              << ", \"Transmission\": " << (trans_sum / n_trans)
              << ", \"Dosage\": " << (dosage_sum / n_dosage)
              << "}\n";
    return 0;
}
