#include "api.h"
#include <limits>
namespace forest {
auto make_bundles(const Phylo_tree& t,const Groups& groups,int bit)->std::vector<Bundle_event>{
 int G=groups.size();
 std::vector<int> label(t.size(),G);
 for(int j=G-1;j>=0;j--){
    int i=groups[j][0];
    for(int v:groups[j]){
       while(i!=v){if(i<v)i=t.at(i).parent;else v=t.at(v).parent;}
    }
    label[i]=j;
 }
 std::vector<Bundle_event> events;
 auto visit=[&](auto&& self,int i,int b,int g,double start)->void{
    auto& n=t.at(i);
    if(n.missing)return;
    events.push_back({start,true,2*g+b});
    for(double x:n.flips){
       events.push_back({x,false,2*g+b});
       b^=1;
       events.push_back({x,true,2*g+b});
    }
    events.push_back({n.t,false,2*g+b});
    for(int v:n.children)self(self,v,b,label[i]==G?g:label[i],n.t);
 };
 visit(visit,t.root,bit,G,-INFINITY);
 return events;
}
}
