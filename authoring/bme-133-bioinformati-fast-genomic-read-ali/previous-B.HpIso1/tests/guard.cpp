#include "panel.hpp"
#include <stdexcept>
vector<Pick> checked(const Library& l,const vector<Hit>& h){
    auto p=mb_pair(l,h);
    for(auto r:p){
        const auto& x=h.at(r.hit);
        for(auto s:{&x.ext[0].rows.at(r.left).ops,&x.ext[1].rows.at(r.right).ops})
            if(s->empty()||s->size()>296||s->find_first_not_of("MID")!=string::npos)
                throw runtime_error("invalid row");
    }
    return p;
}
