#pragma once
#include <bits/stdc++.h>
constexpr int CAP=128, MAXH=512;
struct alignas(4) Read {
    uint8_t seq[CAP], q[CAP], ins[CAP], del[CAP], gap[CAP];
    int m;
};
struct Fragment { uint8_t seq[MAXH]; int n, right; };
struct Edge { int left, right, n; };
struct Weight { double p, count; };
struct Boundary { Weight m[CAP], i[CAP], d[CAP], total; };
struct Answer { double log10p, mean; };
struct Panel {
    std::vector<Read> reads;
    std::vector<std::string> hap;
    bool load(std::istream& in){
        int r,h;
        if(!(in>>r>>h)) return false;
        reads.assign(r,{}); hap.resize(h);
        for(auto& x:reads){
            std::string s; in>>s;
            x.m=s.size();
            std::copy(s.begin(),s.end(),x.seq);
            for(auto p:{x.q,x.ins,x.del,x.gap}){
                in>>s;
                for(int i=0;i<x.m;i++) p[i]=s[i]-33;
            }
        }
        for(auto& s:hap) in>>s;
        return true;
    }
};
