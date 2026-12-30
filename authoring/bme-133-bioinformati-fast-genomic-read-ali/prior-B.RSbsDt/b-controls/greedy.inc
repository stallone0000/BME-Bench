#include <algorithm>
#include <set>
#include <tuple>
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits){
    using Key=tuple<int,int,int>;
    set<Key> selected,rows;
    vector<Pick> result;
    while(result.size()<9){
        double top=0;
        Pick best{};
        for(int i=0;i<(int)hits.size();i++){
            auto& hit=hits[i];
            auto& u=hit.ext[0]; auto& v=hit.ext[1];
            auto score=[&](Weights a,Weights b){
                return hit.locus.prior*((1-l.mix)*a[0]*b[0]+l.mix*a[1]*b[1]);};
            for(int a=0;a<(int)u.rows.size();a++)for(int b=0;b<(int)v.rows.size();b++){
                if(selected.count({i,a,b}))continue;
                bool left=!rows.count({i,0,a}),right=!rows.count({i,1,b});
                if(rows.size()+left+right>8)continue;
                auto x=u.rows[a].value,y=v.rows[b].value;
                double gain=score(x,y)+.5*(left*score(x,v.total)+right*score(u.total,y));
                if(gain>top)top=gain,best={i,a,b};
            }
        }
        if(!top)break;
        result.push_back(best);
        selected.emplace(best.hit,best.left,best.right);
        rows.emplace(best.hit,0,best.left);
        rows.emplace(best.hit,1,best.right);
    }
    return result;
}
