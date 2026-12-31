#include "trainer.hpp"
namespace assist {
VectorXf OnlineTrainer::update_history(const VectorXf& h_prev,
                                        const VectorXf& s_t,
                                        float alpha) {


    VectorXf s_slice = s_t.head(HISTORY_DIM);
    return ema_update(h_prev, s_slice, alpha);
}

}
