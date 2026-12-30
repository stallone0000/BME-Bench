#include "kernel.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
using namespace panel;
int main() {
    Family f{2,2,{.3,.7,.6,.4},{0,0,0,1,1,2,2,2,2},
        {{0,3,.73,{.13,.5,.4,3.4},{.38,.009}},
         {3,2,0.,{.7,2,1,3},{.4}},
         {5,4,1.,{1,.4,4,1},{.5,0.,.08}}},
        {{.1,.6,.2,.1},{.8,.05,.1,.05},{.25,.15,.1,.5},{.1,.1,.7,.1},
         {.3,.25,.2,.25},{.1,.35,.5,.05},{.1,.2,.3,.4},{.4,.1,.3,.2},{.6,.1,.2,.1}}};
    Calls actual=resolve(f);
    Matrix copy(4,Row(4)),origin(9,Row(4));
    double z=0;
    for(int mask=0;mask<256;mask++){
        double p=1;
        int x[4][2];
        for(int c=0;c<4;c++)for(int l=0;l<2;l++){
            x[c][l]=2*l+((mask>>(c*2+l))&1);
            p*=f.frequency[x[c][l]];
        }
        Matrix r(9,Row(4));
        for(auto& part:f.partitions){
            int s=f.member[part.begin];
            Row d(4);
            for(int l=0;l<2;l++)for(int c:{s==1?2:0,s==0?1:(s==1?3:2)})
                d[x[c][l]]+=part.capture[x[c][l]];
            double tot=std::accumulate(d.begin(),d.end(),0.);
            for(double& v:d) v/=tot;
            double local=0;
            // Enumerate ordered templates, including the singleton event b=-1,
            // and every binary trajectory. No recursion or genome contraction.
            for(int a=0;a<4;a++)for(int b=-1;b<4;b++)
            for(int seq=0;seq<(b<0?1:1<<part.count);seq++){
                double weight=d[a]*(b<0?1-part.collision:.5*part.collision*d[b]);
                int label[4];
                for(int j=0;j<part.count;j++){
                    label[j]=((seq>>j)&1)?b:a;
                    weight*=f.evidence[j+part.begin][label[j]]+1e-7;
                    if(j && b>=0) {
                        double t=part.switch_prob[j-1];
                        weight*=((seq^(seq>>1))>>(j-1))&1?t:1-t;
                    }
                }
                local+=weight;
                for(int j=0;j<part.count;j++) r[j+part.begin][label[j]]+=weight;
            }
            p*=local;
            for(int j=0;j<part.count;j++) for(double& v:r[part.begin+j]) v/=local;
        }
        z+=p;
        for(int c=0;c<4;c++)for(int l=0;l<2;l++)copy[c][x[c][l]]+=p;
        for(int j=0;j<9;j++)for(int k=0;k<4;k++)origin[j][k]+=p*r[j][k];
    }
    for(int c=0;c<4;c++)for(int k=0;k<4;k++)
        assert(std::abs(copy[c][k]/z-actual.copies[c][k])<1e-9);
    for(int j=0;j<9;j++)for(int k=0;k<4;k++)
        assert(std::abs(.99999*origin[j][k]/z+.00001/4-actual.origin[j][k])<1e-9);
    std::cout<<"Direct enumeration of all 256 trios, all template and trajectory choices agrees within 1e-9.\n";
}
