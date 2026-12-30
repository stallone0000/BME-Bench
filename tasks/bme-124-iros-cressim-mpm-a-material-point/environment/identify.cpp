#include "api.h"
namespace tissue {
Params identify(const Record& data) {
    // TODO: estimate the specimen parameters, data.phase and data.bank.
    Params p;
    for(int i=0;i<12;i++) p[i]=(low[i]+high[i])/2;
    return p;
}
}
