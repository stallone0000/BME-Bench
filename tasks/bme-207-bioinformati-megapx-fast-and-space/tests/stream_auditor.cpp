#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <grp.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// Self-contained SHA-256 for exact layout & stdout fingerprinting
struct SHA256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t buflen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };

    SHA256() { reset(); }
    void reset() {
        state[0]=0x6a09e667; state[1]=0xbb67ae85; state[2]=0x3c6ef372; state[3]=0xa54ff53a;
        state[4]=0x510e527f; state[5]=0x9b05688c; state[6]=0x1f83d9ab; state[7]=0x5be0cd19;
        bitlen = 0; buflen = 0;
    }
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void transform(const uint8_t b[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4*i])<<24)|(uint32_t(b[4*i+1])<<16)|(uint32_t(b[4*i+2])<<8)|uint32_t(b[4*i+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=state[0],bb=state[1],c=state[2],d=state[3],e=state[4],f=state[5],g=state[6],h=state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        state[0]+=a; state[1]+=bb; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = p[i];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
    }
    std::string hex() const {
        SHA256 copy = *this;
        uint64_t total_bits = copy.bitlen + copy.buflen * 8ULL;
        copy.buf[copy.buflen++] = 0x80;
        if (copy.buflen > 56) {
            while (copy.buflen < 64) copy.buf[copy.buflen++] = 0;
            copy.transform(copy.buf);
            copy.buflen = 0;
        }
        while (copy.buflen < 56) copy.buf[copy.buflen++] = 0;
        for (int i = 7; i >= 0; --i) copy.buf[56 + (7 - i)] = uint8_t((total_bits >> (i * 8)) & 0xFF);
        copy.transform(copy.buf);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) oss << std::setw(8) << copy.state[i];
        return oss.str();
    }
};

static const char* AA = "ACDEFGHIKLMNPQRSTVWY";
static constexpr uint32_t MAX_KEY = 3200000u;
static constexpr uint64_t MAX_STORAGE_BITS = 800000000ULL;
static constexpr uint64_t MAX_STDOUT_BYTES = 384ULL * 1024 * 1024;
static constexpr uint64_t RLIMIT_AS_BYTES = 2304ULL * 1024 * 1024;

static int aa_to_digit(char c) {
    static const int tbl[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1, 0,-1, 1, 2, 3, 4, 5, 6, 7,-1, 8, 9,10,11,-1,
        12,13,14,15,16,-1,17,18,-1,19,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    return tbl[static_cast<unsigned char>(c)];
}

struct RefScores {
    int mat[20][20]{};
    std::vector<std::pair<int, int>> nbrs[20];
    explicit RefScores(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open scores file: " + path);
        std::string line;
        std::vector<int> cols;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            if (cols.empty()) {
                char c;
                while (iss >> c) {
                    int d = aa_to_digit(c);
                    if (d < 0) throw std::runtime_error("bad aa in scores header");
                    cols.push_back(d);
                }
            } else {
                char rc;
                iss >> rc;
                int r = aa_to_digit(rc);
                for (int c : cols) {
                    int v;
                    iss >> v;
                    mat[r][c] = v;
                }
            }
        }
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) nbrs[i].push_back({j, mat[i][i] - mat[i][j]});
            std::sort(nbrs[i].begin(), nbrs[i].end(),
                      [](auto a, auto b) { return a.second < b.second; });
        }
    }

    std::vector<uint32_t> expand(const std::string& token, int L) const {
        if (token == "-") return {};
        std::vector<uint32_t> out;
        size_t start = 0;
        while (start <= token.size()) {
            size_t end = token.find('*', start);
            if (end == std::string::npos) end = token.size();
            if (end - start >= 5) {
                for (size_t p = start; p + 5 <= end; ++p) {
                    int w[5];
                    for (int k = 0; k < 5; ++k) {
                        w[k] = aa_to_digit(token[p + k]);
                        if (w[k] < 0) throw std::runtime_error("invalid amino acid in reference");
                    }
                    auto dfs = [&](auto&& self, int pos, uint32_t cur, int rem) -> void {
                        if (pos == 5) { out.push_back(cur); return; }
                        for (auto [nb, dl] : nbrs[w[pos]]) {
                            if (dl > rem) break;
                            self(self, pos + 1, cur * 20u + static_cast<uint32_t>(nb), rem - dl);
                        }
                    };
                    dfs(dfs, 0, 0, L);
                }
            }
            if (end == token.size()) break;
            start = end + 1;
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

struct QuerySpec {
    uint32_t D;
    std::string peptide;
    std::vector<uint32_t> words;
};

struct EpochSpec {
    uint32_t refresh = 0;
    uint32_t revision = 0;
    std::array<std::vector<std::string>, 3> blocks; // at e=0 all 3 used; at e>0 only blocks[refresh] used
    std::vector<QuerySpec> queries;
};

struct StreamSpec {
    uint32_t B = 0, T = 0;
    int L = 0;
    std::array<std::vector<uint32_t>, 3> cohort;
    std::vector<EpochSpec> epochs;
};

static StreamSpec load_stream_spec(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open stream spec: " + path);
    StreamSpec spec;
    if (!(in >> spec.B >> spec.T >> spec.L)) throw std::runtime_error("bad header in stream spec");
    for (int s = 1; s <= 2; ++s) {
        spec.cohort[s].resize(spec.B);
        for (uint32_t b = 0; b < spec.B; ++b) in >> spec.cohort[s][b];
    }
    spec.epochs.resize(spec.T);
    for (uint32_t e = 0; e < spec.T; ++e) {
        auto& ep = spec.epochs[e];
        if (e > 0) in >> ep.refresh >> ep.revision;
        for (uint32_t s = 0; s < 3; ++s) {
            if (e == 0 || s == ep.refresh) {
                ep.blocks[s].resize(spec.B);
                for (uint32_t b = 0; b < spec.B; ++b) in >> ep.blocks[s][b];
            }
        }
        size_t Q = 0;
        in >> Q;
        ep.queries.resize(Q);
        for (size_t q = 0; q < Q; ++q) {
            in >> ep.queries[q].D >> ep.queries[q].peptide;
            const std::string& s = ep.queries[q].peptide;
            for (size_t i = 0; i + 5 <= s.size(); ++i) {
                uint32_t x = 0;
                for (size_t k = 0; k < 5; ++k) x = x * 20u + static_cast<uint32_t>(aa_to_digit(s[i + k]));
                ep.queries[q].words.push_back(x);
            }
        }
    }
    if (!in) throw std::runtime_error("truncated stream spec");
    return spec;
}

static inline size_t filter_row(uint32_t x, unsigned i, size_t nrows) {
    uint64_t v = x + 0x9e3779b97f4a7c15ULL * (1 + i);
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<size_t>((v ^ (v >> 31)) % nrows);
}

struct ChildPipe {
    pid_t pid = -1;
    int to_child = -1;
    int from_child = -1;
    std::chrono::steady_clock::time_point deadline;
    uint64_t total_stdout = 0;
    SHA256 stdout_hasher;
    bool alive = false;

    void kill_and_reap() {
        if (to_child >= 0) { close(to_child); to_child = -1; }
        if (from_child >= 0) { close(from_child); from_child = -1; }
        if (pid > 0 && alive) {
            kill(pid, SIGKILL);
            int st = 0;
            waitpid(pid, &st, 0);
            alive = false;
        }
    }
    ~ChildPipe() { kill_and_reap(); }

    int remaining_ms() const {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return 0;
        return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    }

    void write_all(const std::string& data) {
        const char* p = data.data();
        size_t rem = data.size();
        while (rem > 0) {
            int ms = remaining_ms();
            if (ms <= 0) throw std::runtime_error("timeout while writing to candidate stdin");
            struct pollfd pfd{to_child, POLLOUT, 0};
            int rc = poll(&pfd, 1, ms);
            if (rc < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll error writing to candidate");
            }
            if (rc == 0) throw std::runtime_error("timeout while writing to candidate stdin");
            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                throw std::runtime_error("candidate closed stdin prematurely or crashed");
            }
            ssize_t n = write(to_child, p, rem);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                throw std::runtime_error("write error to candidate stdin");
            }
            p += n;
            rem -= static_cast<size_t>(n);
        }
    }

    void read_exact(void* dst, size_t len, SHA256* extra_hasher = nullptr) {
        if (total_stdout + len > MAX_STDOUT_BYTES) {
            throw std::runtime_error("candidate stdout exceeded 384 MiB limit");
        }
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        while (rem > 0) {
            int ms = remaining_ms();
            if (ms <= 0) throw std::runtime_error("timeout waiting for candidate stdout");
            struct pollfd pfd{from_child, POLLIN, 0};
            int rc = poll(&pfd, 1, ms);
            if (rc < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("poll error reading from candidate");
            }
            if (rc == 0) throw std::runtime_error("timeout waiting for candidate stdout");
            ssize_t n = read(from_child, p, rem);
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                throw std::runtime_error("read error from candidate stdout");
            }
            if (n == 0) throw std::runtime_error("unexpected EOF on candidate stdout");
            stdout_hasher.update(p, static_cast<size_t>(n));
            if (extra_hasher) extra_hasher->update(p, static_cast<size_t>(n));
            p += n;
            rem -= static_cast<size_t>(n);
            total_stdout += static_cast<uint64_t>(n);
        }
    }

    uint32_t read_u32(SHA256* extra_hasher = nullptr) {
        uint32_t v = 0;
        read_exact(&v, 4, extra_hasher);
        return v;
    }

    void finish_and_check_exit() {
        if (to_child >= 0) { close(to_child); to_child = -1; }
        // Check for EOF and zero trailing bytes
        uint8_t extra[16];
        while (true) {
            int ms = remaining_ms();
            if (ms <= 0) throw std::runtime_error("timeout waiting for candidate exit/EOF");
            struct pollfd pfd{from_child, POLLIN, 0};
            int rc = poll(&pfd, 1, ms);
            if (rc < 0) { if (errno == EINTR) continue; throw std::runtime_error("poll error at EOF"); }
            if (rc == 0) throw std::runtime_error("timeout waiting for candidate EOF");
            ssize_t n = read(from_child, extra, sizeof(extra));
            if (n < 0) { if (errno == EINTR || errno == EAGAIN) continue; throw std::runtime_error("read error at EOF"); }
            if (n > 0) throw std::runtime_error("candidate emitted trailing bytes after final epoch");
            break;
        }
        close(from_child); from_child = -1;
        while (true) {
            int st = 0;
            pid_t w = waitpid(pid, &st, WNOHANG);
            if (w == pid) {
                alive = false;
                if (!WIFEXITED(st)) {
                    int sig = WIFSIGNALED(st) ? WTERMSIG(st) : 0;
                    throw std::runtime_error("candidate terminated by signal " + std::to_string(sig));
                }
                if (WEXITSTATUS(st) != 0) {
                    throw std::runtime_error("candidate exited with status " + std::to_string(WEXITSTATUS(st)));
                }
                return;
            }
            if (remaining_ms() <= 0) throw std::runtime_error("timeout waiting for candidate process exit");
            usleep(5000);
        }
    }
};

static void spawn_candidate(ChildPipe& cp, const std::string& bin_path, const std::string& run_dir, double timeout_sec) {
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) throw std::runtime_error("pipe() failed");
    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed");
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(in_pipe[0]); close(in_pipe[1]);
        close(out_pipe[0]); close(out_pipe[1]);
        // Close any higher FDs
        long maxfd = sysconf(_SC_OPEN_MAX);
        if (maxfd < 0 || maxfd > 4096) maxfd = 4096;
        for (int fd = 3; fd < maxfd; ++fd) close(fd);
        if (chdir(run_dir.c_str()) != 0) _exit(126);
        struct rlimit rl_as{RLIMIT_AS_BYTES, RLIMIT_AS_BYTES};
        setrlimit(RLIMIT_AS, &rl_as);
        struct rlimit rl_core{0, 0};
        setrlimit(RLIMIT_CORE, &rl_core);
        if (geteuid() == 0) {
            if (setgroups(0, nullptr) != 0) _exit(125);
            if (setgid(65534) != 0) _exit(125);
            if (setuid(65534) != 0) _exit(125);
        }
        char* const argv[] = {const_cast<char*>(bin_path.c_str()), nullptr};
        execv(bin_path.c_str(), argv);
        _exit(127);
    }
    close(in_pipe[0]);
    close(out_pipe[1]);
    fcntl(in_pipe[1], F_SETFL, O_NONBLOCK);
    fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    cp.pid = pid;
    cp.to_child = in_pipe[1];
    cp.from_child = out_pipe[0];
    cp.alive = true;
    cp.deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(static_cast<int64_t>(timeout_sec * 1000.0));
}

struct PanelRecord {
    uint32_t rows = 0, hashes = 0;
    uint64_t charge_bits = 0;
    std::string image_sha256;
    std::vector<uint32_t> raw_words;
    struct LaneRec {
        std::vector<uint32_t> labels;
        std::vector<uint32_t> sorted_words;
    };
    std::vector<LaneRec> lanes;
};

struct EpochMetrics {
    uint64_t E = 0;
    uint64_t W = 0;
    uint64_t active_bits = 0;
    uint64_t build_writes = 0;
    uint64_t max_H = 0;
    uint64_t F = 0;
    uint64_t max_G = 0;
    uint64_t max_V = 0;
    std::array<uint64_t, 3> H{};
    std::array<uint64_t, 3> V{};
    std::array<uint64_t, 3> U{};
    std::array<uint64_t, 3> G{};
    uint32_t panel_count = 0;
    std::string layout_sha256;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    if (argc < 6) {
        std::cerr << "usage: stream_auditor <bin> <run_dir> <scores> <stream_spec> <timeout_sec>\n";
        return 2;
    }
    std::string bin_path = argv[1];
    std::string run_dir = argv[2];
    std::string scores_path = argv[3];
    std::string spec_path = argv[4];
    double timeout_sec = std::stod(argv[5]);

    auto t_start = std::chrono::steady_clock::now();
    std::vector<EpochMetrics> ep_metrics;
    std::string stdout_hash;
    uint64_t total_stdout = 0;
    uint32_t B_out = 0;

    try {
        RefScores ref(scores_path);
        StreamSpec spec = load_stream_spec(spec_path);
        uint32_t B = spec.B;
        B_out = B;
        size_t WPK = (B + 63) / 64; // words per key

        // Current source expanded keys per bin
        std::array<std::vector<std::vector<uint32_t>>, 3> cur_sources;
        for (int s = 0; s < 3; ++s) cur_sources[s].resize(B);

        // Flat bitsets: [MAX_KEY * WPK]
        std::vector<uint64_t> expected_mask(static_cast<size_t>(MAX_KEY) * WPK, 0);
        std::vector<uint64_t> covered_mask(static_cast<size_t>(MAX_KEY) * WPK, 0);
        std::vector<uint32_t> key_stamp(MAX_KEY, 0);
        uint32_t stamp = 1;

        // Track previous channel panel images: map<sha256, vector<pair<raw_words, charge_bits>>>
        struct ImgEntry { std::vector<uint32_t> raw; uint64_t charge; };
        std::array<std::unordered_map<std::string, std::vector<ImgEntry>>, 3> prev_chan;
        std::vector<std::array<uint64_t, 3>> U_hist(spec.T, {0, 0, 0});

        ChildPipe cp;
        spawn_candidate(cp, bin_path, run_dir, timeout_sec);

        for (uint32_t e = 0; e < spec.T; ++e) {
            const auto& ep = spec.epochs[e];
            // 1. Update reference expansions and build expected_mask
            for (uint32_t s = 0; s < 3; ++s) {
                if (e == 0 || s == ep.refresh) {
                    for (uint32_t b = 0; b < B; ++b) {
                        cur_sources[s][b] = ref.expand(ep.blocks[s][b], spec.L);
                    }
                }
            }
            std::fill(expected_mask.begin(), expected_mask.end(), 0ULL);
            std::fill(covered_mask.begin(), covered_mask.end(), 0ULL);
            uint64_t E_epoch = 0;
            for (uint32_t b = 0; b < B; ++b) {
                size_t widx = b >> 6;
                uint64_t bit = 1ULL << (b & 63);
                for (int s = 0; s < 3; ++s) {
                    for (uint32_t x : cur_sources[s][b]) {
                        uint64_t& word = expected_mask[static_cast<size_t>(x) * WPK + widx];
                        if ((word & bit) == 0) {
                            word |= bit;
                            E_epoch++;
                        }
                    }
                }
            }

            // 2. Send reference exchange to candidate
            std::ostringstream send_ref;
            if (e == 0) {
                send_ref << spec.B << ' ' << spec.T << ' ' << spec.L << '\n';
                for (int s = 1; s <= 2; ++s) {
                    for (uint32_t b = 0; b < B; ++b) {
                        if (b) send_ref << ' ';
                        send_ref << spec.cohort[s][b];
                    }
                    send_ref << '\n';
                }
            } else {
                send_ref << ep.refresh << ' ' << ep.revision << '\n';
            }
            for (uint32_t s = 0; s < 3; ++s) {
                if (e == 0 || s == ep.refresh) {
                    for (uint32_t b = 0; b < B; ++b) {
                        if (b) send_ref << ' ';
                        send_ref << ep.blocks[s][b];
                    }
                    send_ref << '\n';
                }
            }
            cp.write_all(send_ref.str());

            // 3. Read and validate committed layout BEFORE sending queries!
            SHA256 layout_hasher;
            uint32_t panel_cnt = cp.read_u32(&layout_hasher);
            if (panel_cnt < 1 || panel_cnt > 128) {
                throw std::runtime_error("epoch " + std::to_string(e) + ": panel_cnt out of range: " + std::to_string(panel_cnt));
            }

            EpochMetrics em;
            em.E = E_epoch;
            em.panel_count = panel_cnt;
            std::vector<PanelRecord> panels(panel_cnt);
            std::unordered_map<std::string, std::vector<std::vector<uint32_t>>> epoch_images;
            std::array<std::unordered_map<std::string, std::vector<ImgEntry>>, 3> curr_chan;

            uint64_t covered_inc = 0;
            uint64_t lane_mask[8];

            for (uint32_t p = 0; p < panel_cnt; ++p) {
                auto& pr = panels[p];
                SHA256 img_hasher;
                uint32_t hdr[3];
                cp.read_exact(hdr, 12, &layout_hasher);
                img_hasher.update(hdr, 12);
                pr.rows = hdr[0];
                pr.hashes = hdr[1];
                uint32_t lane_cnt = hdr[2];
                if (pr.rows < 1 || pr.rows > 2000000u)
                    throw std::runtime_error("epoch " + std::to_string(e) + " panel " + std::to_string(p) + ": rows out of range");
                if (pr.hashes < 1 || pr.hashes > 5u)
                    throw std::runtime_error("epoch " + std::to_string(e) + " panel " + std::to_string(p) + ": hashes out of range");
                if (lane_cnt < 1 || lane_cnt > 64u)
                    throw std::runtime_error("epoch " + std::to_string(e) + " panel " + std::to_string(p) + ": lane_cnt out of range");

                pr.raw_words.push_back(hdr[0]);
                pr.raw_words.push_back(hdr[1]);
                pr.raw_words.push_back(hdr[2]);
                pr.lanes.resize(lane_cnt);

                uint64_t p_charge = 64ULL * pr.rows;
                for (uint32_t j = 0; j < lane_cnt; ++j) {
                    uint32_t t_cnt = cp.read_u32(&layout_hasher);
                    img_hasher.update(&t_cnt, 4);
                    pr.raw_words.push_back(t_cnt);
                    if (t_cnt < 1 || t_cnt > B)
                        throw std::runtime_error("epoch " + std::to_string(e) + ": invalid label count " + std::to_string(t_cnt));

                    auto& lr = pr.lanes[j];
                    lr.labels.resize(t_cnt);
                    cp.read_exact(lr.labels.data(), static_cast<size_t>(t_cnt) * 4, &layout_hasher);
                    img_hasher.update(lr.labels.data(), static_cast<size_t>(t_cnt) * 4);
                    pr.raw_words.insert(pr.raw_words.end(), lr.labels.begin(), lr.labels.end());

                    std::memset(lane_mask, 0, WPK * sizeof(uint64_t));
                    for (uint32_t b : lr.labels) {
                        if (b >= B) throw std::runtime_error("epoch " + std::to_string(e) + ": label out of range");
                        uint64_t bit = 1ULL << (b & 63);
                        if (lane_mask[b >> 6] & bit)
                            throw std::runtime_error("epoch " + std::to_string(e) + ": duplicate label in lane");
                        lane_mask[b >> 6] |= bit;
                    }

                    uint32_t m_cnt = cp.read_u32(&layout_hasher);
                    img_hasher.update(&m_cnt, 4);
                    pr.raw_words.push_back(m_cnt);
                    if (m_cnt < 1 || m_cnt > MAX_KEY)
                        throw std::runtime_error("epoch " + std::to_string(e) + ": invalid key count " + std::to_string(m_cnt));

                    lr.sorted_words.resize(m_cnt);
                    cp.read_exact(lr.sorted_words.data(), static_cast<size_t>(m_cnt) * 4, &layout_hasher);
                    img_hasher.update(lr.sorted_words.data(), static_cast<size_t>(m_cnt) * 4);
                    pr.raw_words.insert(pr.raw_words.end(), lr.sorted_words.begin(), lr.sorted_words.end());

                    if (++stamp == 0) { std::fill(key_stamp.begin(), key_stamp.end(), 0); stamp = 1; }
                    for (uint32_t x : lr.sorted_words) {
                        if (x >= MAX_KEY) throw std::runtime_error("epoch " + std::to_string(e) + ": key out of range");
                        if (key_stamp[x] == stamp)
                            throw std::runtime_error("epoch " + std::to_string(e) + ": duplicate key in lane");
                        key_stamp[x] = stamp;

                        size_t base = static_cast<size_t>(x) * WPK;
                        for (size_t w = 0; w < WPK; ++w) {
                            uint64_t lm = lane_mask[w];
                            if (!lm) continue;
                            if ((lm & ~expected_mask[base + w]) != 0)
                                throw std::runtime_error("epoch " + std::to_string(e) + ": layout contains spurious (b,x) not in S[b]");
                            if ((lm & covered_mask[base + w]) != 0)
                                throw std::runtime_error("epoch " + std::to_string(e) + ": layout double-covers (b,x)");
                            covered_mask[base + w] |= lm;
                        }
                    }
                    covered_inc += static_cast<uint64_t>(t_cnt) * static_cast<uint64_t>(m_cnt);
                    p_charge += 64ULL + 16ULL * static_cast<uint64_t>(t_cnt);
                    em.build_writes += static_cast<uint64_t>(pr.hashes) * static_cast<uint64_t>(m_cnt);
                    std::sort(lr.sorted_words.begin(), lr.sorted_words.end());
                }

                pr.charge_bits = p_charge;
                pr.image_sha256 = img_hasher.hex();

                // Check no duplicate panel images within epoch (across ALL channels)
                auto& bucket = epoch_images[pr.image_sha256];
                for (const auto& existing : bucket) {
                    if (existing == pr.raw_words) {
                        throw std::runtime_error("epoch " + std::to_string(e) + ": duplicate panel image within epoch");
                    }
                }
                bucket.push_back(pr.raw_words);

                em.active_bits += p_charge;
                if (em.active_bits > MAX_STORAGE_BITS) {
                    throw std::runtime_error("epoch " + std::to_string(e) + ": total active storage exceeds 800000000 bits");
                }
                uint32_t d = p % 3;
                em.H[d] += pr.hashes;
                curr_chan[d][pr.image_sha256].push_back({pr.raw_words, pr.charge_bits});
            }

            if (covered_inc != E_epoch) {
                throw std::runtime_error("epoch " + std::to_string(e) + ": exact cover incomplete: covered " +
                                         std::to_string(covered_inc) + " != E " + std::to_string(E_epoch));
            }
            em.layout_sha256 = layout_hasher.hex();
            em.max_H = std::max({em.H[0], em.H[1], em.H[2]});

            // Compute channel continuity V[d,e], U[d,e], G[d,e]
            auto has_image = [](const std::unordered_map<std::string, std::vector<ImgEntry>>& mp,
                                const std::string& hash, const std::vector<uint32_t>& raw) -> bool {
                auto it = mp.find(hash);
                if (it == mp.end()) return false;
                for (const auto& ent : it->second) if (ent.raw == raw) return true;
                return false;
            };
            for (int d = 0; d < 3; ++d) {
                for (const auto& [h, vec] : curr_chan[d]) {
                    for (const auto& ent : vec) {
                        if (e == 0 || !has_image(prev_chan[d], h, ent.raw)) {
                            em.V[d] += ent.charge;
                        }
                    }
                }
                if (e > 0) {
                    for (const auto& [h, vec] : prev_chan[d]) {
                        for (const auto& ent : vec) {
                            if (!has_image(curr_chan[d], h, ent.raw)) {
                                em.U[d] += ent.charge;
                            }
                        }
                    }
                }
                U_hist[e][d] = em.U[d];
                em.G[d] = U_hist[e][d] + (e >= 1 ? U_hist[e - 1][d] : 0ULL) + (e >= 2 ? U_hist[e - 2][d] : 0ULL);
            }
            em.max_V = std::max({em.V[0], em.V[1], em.V[2]});
            em.max_G = std::max({em.G[0], em.G[1], em.G[2]});
            prev_chan = std::move(curr_chan);

            // 4. Send queries ONLY AFTER layout is fully received & verified
            std::ostringstream send_q;
            send_q << ep.queries.size() << '\n';
            for (const auto& q : ep.queries) {
                send_q << q.D << ' ' << q.peptide << '\n';
            }
            cp.write_all(send_q.str());

            // 5. Read results from candidate
            size_t Q = ep.queries.size();
            size_t res_words = Q * B + Q + B;
            std::vector<uint32_t> got(res_words);
            cp.read_exact(got.data(), res_words * 4);

            // 6. Rebuild all filters and verify exact R, A, F, row_sums, col_sums
            std::vector<std::vector<uint64_t>> filters(panel_cnt);
            for (uint32_t p = 0; p < panel_cnt; ++p) {
                filters[p].assign(panels[p].rows, 0ULL);
                uint32_t h = panels[p].hashes;
                uint32_t nr = panels[p].rows;
                for (uint32_t j = 0; j < panels[p].lanes.size(); ++j) {
                    uint64_t bit = 1ULL << j;
                    for (uint32_t x : panels[p].lanes[j].sorted_words) {
                        for (uint32_t i = 0; i < h; ++i) {
                            filters[p][filter_row(x, i, nr)] |= bit;
                        }
                    }
                }
            }

            std::vector<uint32_t> row_sums(Q, 0);
            std::vector<uint32_t> col_sums(B, 0);
            std::vector<uint32_t> R_cnt(B, 0), C_cnt(B, 0), seen_pos(B, 0);
            uint32_t pos_mark = 0;
            uint64_t W_epoch = 0;
            uint64_t F_epoch = 0;

            for (size_t q = 0; q < Q; ++q) {
                const auto& qs = ep.queries[q];
                size_t y = qs.words.size();
                W_epoch += y;
                std::fill(R_cnt.begin(), R_cnt.end(), 0);
                std::fill(C_cnt.begin(), C_cnt.end(), 0);

                for (size_t pos = 0; pos < y; ++pos) {
                    uint32_t x = qs.words[pos];
                    if (++pos_mark == 0) { std::fill(seen_pos.begin(), seen_pos.end(), 0); pos_mark = 1; }
                    // Exact C increment via expected_mask[x]
                    size_t base = static_cast<size_t>(x) * WPK;
                    for (size_t w = 0; w < WPK; ++w) {
                        uint64_t m = expected_mask[base + w];
                        while (m) {
                            unsigned bit = static_cast<unsigned>(std::countr_zero(m));
                            m &= m - 1;
                            C_cnt[(w << 6) + bit]++;
                        }
                    }
                    // Probe all panels
                    for (uint32_t p = 0; p < panel_cnt; ++p) {
                        uint64_t fired = ~0ULL;
                        uint32_t h = panels[p].hashes;
                        uint32_t nr = panels[p].rows;
                        const auto& fdata = filters[p];
                        for (uint32_t i = 0; i < h; ++i) {
                            fired &= fdata[filter_row(x, i, nr)];
                        }
                        while (fired) {
                            unsigned j = static_cast<unsigned>(std::countr_zero(fired));
                            fired &= fired - 1;
                            const auto& lr = panels[p].lanes[j];
                            if (!std::binary_search(lr.sorted_words.begin(), lr.sorted_words.end(), x)) {
                                F_epoch += lr.labels.size();
                            }
                            for (uint32_t b : lr.labels) {
                                if (seen_pos[b] != pos_mark) {
                                    seen_pos[b] = pos_mark;
                                    R_cnt[b]++;
                                }
                            }
                        }
                    }
                }

                for (uint32_t b = 0; b < B; ++b) {
                    if (R_cnt[b] < C_cnt[b]) {
                        throw std::runtime_error("internal verifier error: R < C");
                    }
                    uint32_t A = (100ULL * C_cnt[b] >= static_cast<uint64_t>(qs.D) * y) ? 1u : 0u;
                    uint32_t exp_val = R_cnt[b] + 256u * A;
                    uint32_t got_val = got[q * B + b];
                    if (got_val != exp_val) {
                        throw std::runtime_error("epoch " + std::to_string(e) + " cell (" + std::to_string(q) + "," +
                                                 std::to_string(b) + ") mismatch: got=" + std::to_string(got_val) +
                                                 " (R=" + std::to_string(got_val & 255) + ",A=" + std::to_string(got_val >> 8) +
                                                 ") exp=" + std::to_string(exp_val) +
                                                 " (R=" + std::to_string(R_cnt[b]) + ",A=" + std::to_string(A) + ")");
                    }
                    row_sums[q] += A;
                    col_sums[b] += A;
                }
            }
            for (size_t q = 0; q < Q; ++q) {
                uint32_t g = got[Q * B + q];
                if (g != row_sums[q]) {
                    throw std::runtime_error("epoch " + std::to_string(e) + " row sum mismatch at q=" +
                                             std::to_string(q) + ": got=" + std::to_string(g) + " exp=" + std::to_string(row_sums[q]));
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t g = got[Q * B + Q + b];
                if (g != col_sums[b]) {
                    throw std::runtime_error("epoch " + std::to_string(e) + " col sum mismatch at b=" +
                                             std::to_string(b) + ": got=" + std::to_string(g) + " exp=" + std::to_string(col_sums[b]));
                }
            }

            em.W = W_epoch;
            em.F = F_epoch;
            ep_metrics.push_back(std::move(em));
        }

        cp.finish_and_check_exit();
        stdout_hash = cp.stdout_hasher.hex();
        total_stdout = cp.total_stdout;

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "{\"ok\":true,\"B\":" << B_out
                  << ",\"elapsed_sec\":" << std::fixed << std::setprecision(4) << elapsed
                  << ",\"stdout_bytes\":" << total_stdout
                  << ",\"stdout_sha256\":\"" << stdout_hash << "\",\"epochs\":[";
        for (size_t e = 0; e < ep_metrics.size(); ++e) {
            const auto& m = ep_metrics[e];
            if (e) std::cout << ",";
            std::cout << "{\"E\":" << m.E << ",\"W\":" << m.W
                      << ",\"active_bits\":" << m.active_bits
                      << ",\"build_writes\":" << m.build_writes
                      << ",\"max_H\":" << m.max_H
                      << ",\"F\":" << m.F
                      << ",\"max_G\":" << m.max_G
                      << ",\"max_V\":" << m.max_V
                      << ",\"panel_count\":" << m.panel_count
                      << ",\"H\":[" << m.H[0] << "," << m.H[1] << "," << m.H[2] << "]"
                      << ",\"V\":[" << m.V[0] << "," << m.V[1] << "," << m.V[2] << "]"
                      << ",\"U\":[" << m.U[0] << "," << m.U[1] << "," << m.U[2] << "]"
                      << ",\"G\":[" << m.G[0] << "," << m.G[1] << "," << m.G[2] << "]"
                      << ",\"layout_sha256\":\"" << m.layout_sha256 << "\"}";
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& ex) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "{\"ok\":false,\"elapsed_sec\":" << std::fixed << std::setprecision(4) << elapsed
                  << ",\"error\":\"" << json_escape(ex.what()) << "\"}\n";
        return 0;
    }
}
