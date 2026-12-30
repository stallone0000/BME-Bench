#include "kernel.hpp"
#include "alignment_utils.hpp"
#include <cmath>
#include <array>
#include <unordered_map>

namespace panel {
namespace {
// Likelihoods relative to perfect base calls. Single gaps have three possible
// reference spans. Sum all internal placements, including homopolymer ties.
struct Extension {
    const End& query;
    int n;
    double gap;
    Row ratio, inserted;
    std::unordered_map<std::string_view,double> cache;
    Extension(const End& q,double rate):query(q),n(q.bases.size()),gap(rate) {
        for(char c:q.quality) {
            double e=phred_to_prob(c-33);
            ratio.push_back(e/(3*(1-e)));
            inserted.push_back(.25/(1-e));
        }
    }

    double score(Window w) {
        int d=w.diagonal-w.start;
        int width=w.bases.size();
        if(d < -1 || d+n-1>width) return 1e-60;
        bool interior=d>=1 && d+n+1<=width;
        std::string_view key;
        if(interior) {
            key=w.bases.substr(d-1,n+2);
            auto it=cache.find(key);
            if(it!=cache.end()) return it->second;
        }
        const char* q=query.bases.data();
        // Prefix/suffix on the nominated diagonal, and a single shift
        // in either direction. A correct seed can lie on either flank.
        double match[162],up[162],down[162],suffix[163];
        if(interior) {
            const char* p=key.data()+1;
            for(int j=0;j<n;j++) {
                match[j]=q[j]==p[j]?1:ratio[j];
                up[j]=q[j]==p[j+1]?1:ratio[j];
                down[j]=q[j]==p[j-1]?1:ratio[j];
            }
        } else {
            // A path boundary excludes only placements that cross it.
            for(int j=0;j<n;j++) {
                auto prob=[&](int k) {
                    if(k<0 || k>=width) return 0.;
                    return q[j]==w.bases[k]?1.:ratio[j];
                };
                match[j]=prob(d+j);
                up[j]=prob(d+j+1);
                down[j]=prob(d+j-1);
            }
        }
        suffix[n]=1;
        for(int j=n-1;j>=0;--j) suffix[j]=match[j]*suffix[j+1];
        double ins=0,del=0,preUp=up[0],preDown=down[0];
        for(int j=1;j<n;j++) {
            del+=preDown*suffix[j];
            if(j<n-1) ins+=preUp*inserted[j]*suffix[j+1];
            preUp*=up[j];
            preDown*=down[j];
        }
        double postUp=1,postDown=1,prefix[162];
        prefix[0]=1;
        for(int j=1;j<n;j++) prefix[j]=prefix[j-1]*match[j-1];
        for(int j=n-1;j>0;--j) {
            postUp*=up[j];
            del+=prefix[j]*postUp;
            if(j<n-1) ins+=prefix[j]*inserted[j]*postDown;
            postDown*=down[j];
        }
        double v=(1-gap)*suffix[0]+gap*.5*(ins/(n-2)+del/(n-1));
        if(interior) cache.emplace(key,v);
        return v;
    }
};
}

Row extend(const Library& lib,const End& a,const End& b,const std::vector<Candidate>& c) {
    Extension left(a,lib.gap),right(b,lib.gap);
    Row result;
    for(auto& x:c) {
        int span=x.right.diagonal+int(b.bases.size())-x.left.diagonal;
        double z=(span-lib.mean)/lib.sd;
        double w=left.score(x.left)*right.score(x.right)*std::exp(-.5*z*z)
                 /std::max(1,x.length-span+1);
        result.push_back(w);
    }
    double best=*std::max_element(result.begin(),result.end());
    for(double& x:result) x=std::log(x+best*1e-8+1e-200);
    return result;
}
}
