#include "trainer.hpp"
#include <cstdio>

int main() {
    using namespace assist;
    static_assert(sizeof(Tick)==204 && sizeof(Preview)==16 && sizeof(Update)==68);
    OnlineTrainer trainer;
    std::vector<Tick> last;
    Preview next;
    while (fread(&next, sizeof next, 1, stdin)==1) {
        if (next.ticks==0) {
            trainer = OnlineTrainer{};
            last.clear();
            continue;
        }
        if (fread(last.data(), sizeof(Tick), last.size(), stdin)!=last.size()) return 2;
        Update u=trainer.step(next,last);
        if (fwrite(&u,sizeof u,1,stdout)!=1 || fflush(stdout)) return 3;
        last.resize(next.ticks);
    }
}
