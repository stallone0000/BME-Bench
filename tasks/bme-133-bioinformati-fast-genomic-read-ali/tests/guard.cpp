#include "panel.hpp"
#include <stdexcept>
vector<Pick> checked_pair(const Library& l,const vector<Hit>& hits){
    auto list=mb_pair(l,hits);
    if(list.size()>64)throw runtime_error("list size");
    for(auto p:list){
        auto& h=hits.at(p.hit);
        for(int j=0;j<2;j++){
            auto& s=h.ext[j].rows.at(j?p.right:p.left).ops;
            if(s.empty()||s.size()>296||s.find_first_not_of("MID")!=string::npos)
                throw runtime_error("bad path");
        }
    }
    return list;
}
