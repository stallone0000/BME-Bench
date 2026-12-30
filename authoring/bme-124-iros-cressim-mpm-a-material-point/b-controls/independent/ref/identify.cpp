#include "api.h"
namespace tissue {
Params identify(const Record& data) {
    // TODO: return the calibration for this specimen.
    Params p;
    for(int i=0;i<10;i++) p[i]=(low[i]+high[i])/2;
    return p;
}
}
