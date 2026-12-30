// A fractional charging certificate over all full keys in an entire stream.
// Every distinct key used must miss at least once, even with unlimited memory.
#include "types.hpp"
using namespace std;
struct Node { int child[5]{},freq=0; };
int main(){
  StreamMeta m;
  int stream=0;
  long long pooled=0,total=0,lb=0,norm=0;
  constexpr long long Q=1000000;
  while(m.load(cin)){
    long long T=0;for(auto& r:m.reads)T+=r.m;
    vector<string> h;
    for(int i=0;i<m.num_epochs;++i){
      int H;cin>>H;
      for(int j=0;j<H;++j){string s;cin>>s;h.push_back(s);norm+=s.size()*T;}
    }
    vector<Node> trie(2);
    auto step=[&](int p,char c){
      int a=int(string("ACGTN").find(c));assert(a>=0&&a<5);
      if(!trie[p].child[a]){
        trie[p].child[a]=trie.size();trie.emplace_back();
      }
      return trie[p].child[a];
    };
    for(auto &s:h){
      int l=0,r=1;
      for(int j=0;j+1<int(s.size());++j){
        l=step(l,s[j]);r=step(r,s[s.size()-1-j]);
        ++trie[l].freq;++trie[r].freq;
      }
    }
    for(auto &s:h){
      int l=0,r=1,n=s.size();
      long long charge[MAXH+1]={};
      for(int j=1;j<n;++j){
        l=step(l,s[j-1]);r=step(r,s[n-j]);
        charge[j]+=j*Q/trie[l].freq;
        charge[n-j]+=j*Q/trie[r].freq;
      }
      lb+=T*(*min_element(charge+1,charge+n));
    }
    if(++stream%2==0){
      printf("regime %d %lld %lld %.7f\n",stream/2,lb,norm,double(lb)/Q/norm);
      pooled+=lb; total+=norm; lb=norm=0;
    }
  }
  printf("pooled %lld %lld %.7f\n",pooled,total,double(pooled)/Q/total);
}
