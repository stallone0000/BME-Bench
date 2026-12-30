#pragma once
#include <algorithm>
#include <cstring>
#include "model.hpp"

// One interval of the singular-mass system. See CONTRACT.md.
static bool advance(double t, double dt, const Params &p,
                    const double *prev, double *x) {
    // TODO replace the frozen state with the coupled step.
    std::copy_n(prev, 15, x);
    return true;
}
