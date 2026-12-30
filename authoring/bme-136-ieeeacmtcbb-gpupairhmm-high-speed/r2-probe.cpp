#include "types.hpp"
#include PLAN
using namespace std;
int main() {
 StreamMeta m;
 int idx=0;
 vector<double> v(7),z(7);
 while(m.load(cin)){
   map<FragmentKey,int> cache;
   StreamPlanner planner(m.cache_cap);
   int T=0; for(auto &r:m.reads) T+=r.m;
   for(int ep=0;ep<m.num_epochs;ep++){
     int H;cin>>H;vector<string> h(H);for(auto &s:h)cin>>s;
     auto p=planner.plan_epoch(h);
     map<FragmentKey,int> seen;vector<int> lens[2];
     for(int i=0;i<H;i++){
       auto &s=h[i];int c=p.cuts.at(i);int n=s.size();assert(c>0&&c<n);
       v[0]+=n*T;v[4]+=abs(n-2*c)*T;v[3]+=2*m.reads.size();
       for(bool side:{false,true}){
         FragmentKey k{side,side?s.substr(c):s.substr(0,c)};
         if(cache.count(k)||seen[k]++)continue;
         int d=0;
         if(p.resume)for(auto &[f,x]:cache)if(k.right==f.right && k.seq.size()>f.seq.size()&& k.seq.compare(!side?0:k.seq.size()-f.seq.size(),f.seq.size(),f.seq)==0)d=max(d,int(f.seq.size()));
         int len=k.seq.size()-d;v[1+side]+=T*len;lens[side].push_back(len);
       }
     }
     for(auto &l:lens){
       sort(l.rbegin(),l.rend());for(int i=0;i<l.size();i++)v[5]+=T*(31+l[i-i%4]-l[i]);
       z[0]+=l.size()*m.reads.size();
     }
     map<FragmentKey,int> next;
     for(auto &f:p.retain){
       if(!cache.count(f)){assert(seen.count(f));v[6]+=m.reads.size();}
       next[f]++;
     }
     assert(next.size()<=m.cache_cap&&next.size()==p.retain.size());
     cache.swap(next);
     if(!idx&&getenv("TRACE")){cerr<<ep<<" ";for(auto&[f,x]:cache)cerr<<(f.right?"-":"+")<<f.seq.size()<<" ";cerr<<"jobs "<<lens[0].size()<<" "<<lens[1].size()<<"\n";}
   }
   if(++idx%2==0){
     printf("%2d %.6f %.6f %.6f %.6f %.6f %.6f\n",idx/2,v[1]/v[0],v[2]/v[0],z[0]/v[3],v[4]/v[0],v[5]/v[0],v[6]/v[3]);
     fill(v.begin(),v.end(),0);z[0]=0;
   }
 }
}
