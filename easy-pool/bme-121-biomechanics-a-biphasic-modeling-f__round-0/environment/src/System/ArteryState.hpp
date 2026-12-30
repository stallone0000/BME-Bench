#ifndef SYSTEM_ARTERY_STATE_HPP
#define SYSTEM_ARTERY_STATE_HPP

#include <vector>

struct ArteryVariables {
public:
  std::vector<double> u_s;
  double a;
  double b;
  double q;
};

#endif
