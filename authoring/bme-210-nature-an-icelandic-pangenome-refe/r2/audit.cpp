#include "kernel.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
using namespace panel;

int main() {
    // Interleaved complete trains. Enumerate labelled physical permutations,
    // collision bits, and the single link in each two-fragment pulse.
    Family f{2,2,{.31,.69,.63,.37}};
    for(int t=0;t<4;t++) for(int s=0;s<3;s++){
        int i=f.member.size();
        f.partitions.push_back({i,2,t==0?.99:(t==3&&s==2?0.:.84),
            {.1+s,2.+t,.4+.2*s,7.-t},{t==1&&s==0?0.:.32}});
        for(int a=0;a<2;a++){
            f.member.push_back(s);
            Row r;
            for(int j=0;j<4;j++) r.push_back(1+((i+a+7)*(j+5)+3*j)%17);
            double z=std::accumulate(r.begin(),r.end(),0.);
            for(auto& x:r) x/=z;
            f.evidence.push_back(r);
        }
    }
    auto actual=resolve(f);
    Matrix copies(4,Row(4)),origin(24,Row(4));
    double norm=0;
    long trajectories=0;
    for(int mask=0;mask<256;mask++){
        int label[4][2];
        double prob=1;
        for(int r=0;r<4;r++)for(int l=0;l<2;l++){
            label[r][l]=2*l+((mask>>(2*r+l))&1);
            prob*=f.frequency[label[r][l]];
        }
        Matrix rows(24,Row(4));
        for(int s=0;s<3;s++){
            int z[4];
            for(int l=0;l<2;l++){
                z[2*l]=label[s==1?2:0][l];
                z[2*l+1]=label[s==2?2:2*s+1][l];
            }
            double total=0;
            std::array<int,4> order{0,1,2,3};
            do {
                // Each noninitial pulse has three outcomes: wash, stay, switch.
                for(int code=0;code<27;code++){
                    double w=1;
                    int active=-1, cols[8];
                    for(int t=0,k=3*code;t<4;t++,k/=3){
                        const auto& p=f.partitions[3*t+s];
                        int next=z[order[t]];
                        double pool=0;
                        for(int u=t;u<4;u++) pool+=p.capture[z[order[u]]];
                        w*=p.capture[next]/pool;
                        if(!t || k%3==0){
                            if(t) w*=1-p.collision;
                            cols[2*t]=cols[2*t+1]=next;
                        }else{
                            w*=p.collision*(k%3==1?1-p.switch_prob[0]:p.switch_prob[0]);
                            cols[2*t]=active;
                            cols[2*t+1]=k%3==1?active:next;
                        }
                        active=cols[2*t+1];
                        for(int j=0;j<2;j++) w*=f.evidence[p.begin+j][cols[2*t+j]]+1e-6;
                    }
                    total+=w;
                    trajectories++;
                    for(int j=0;j<8;j++) rows[6*(j/2)+2*s+j%2][cols[j]]+=w;
                }
            } while(std::next_permutation(order.begin(),order.end()));
            prob*=total;
            for(int i=0;i<24;i++) if(f.member[i]==s) for(double& x:rows[i]) x/=total;
        }
        norm+=prob;
        for(int r=0;r<4;r++) for(int l=0;l<2;l++) copies[r][label[r][l]]+=prob;
        for(int i=0;i<24;i++) for(int j=0;j<4;j++) origin[i][j]+=prob*rows[i][j];
    }
    double diff=0;
    auto check=[&](Matrix& a,Matrix& b){
        for(size_t i=0;i<a.size();i++) for(int j=0;j<4;j++){
            double delta=std::abs(a[i][j]/norm-b.at(i).at(j));
            if(!std::isfinite(delta)) throw 1;
            diff=std::max(diff,delta);
        }
    };
    check(origin,actual.origin);
    check(copies,actual.copies);
    std::cout<<"256 trios, "<<trajectories<<" member trajectories, max error "<<diff<<"\n";
    return diff>1e-10;
}
