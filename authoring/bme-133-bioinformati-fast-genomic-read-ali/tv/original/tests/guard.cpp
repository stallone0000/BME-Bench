#include "panel.hpp"
#include <stdexcept>
vector<Pick> checked_pair(const Library& l,const vector<Hit>& hits){
    auto list=mb_pair(l,hits);
    for(auto p:list){
        auto& h=hits.at(p.hit);
        for(auto s:{&h.ext[0].rows.at(p.left).ops,&h.ext[1].rows.at(p.right).ops})
            if(s->empty()||s->size()>296||s->find_first_not_of("MID")!=string::npos)
                throw runtime_error("invalid row");
    }
    return list;
}
