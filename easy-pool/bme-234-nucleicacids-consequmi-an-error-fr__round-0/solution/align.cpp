#include <algorithm>
#include <string>
#include <vector>
using namespace std;

// Diagonal edit frontiers. Keep the furthest reached offset at each cost.
static int distance_to(const string& a,const string& b) {
    int m=a.size(), n=b.size();
    if(!m || !n)return m+n;
    int cap=max(m,n);
    vector<int> v(2*cap+3,-1);
    int *x=&v[cap+1];
    x[1]=0;
    for(int e=0;e<=cap;e++){
        int prev=-1;
        for(int d=-e;d<=e;d++){
            int old=x[d];
            int i=max({prev+1,old+1,x[d+1]});
            int j=i-d;
            while(i<m && j<n && a[i]==b[j]){++i;++j;}
            if(i>=m && j>=n && d==m-n)return e;
            prev=old;
            x[d]=i;
        }
    }
    return cap;
}
extern "C" void score(int rows,int cols,int h,const char*data,int* out){
    vector<string> seq(rows);
    for(auto& s:seq)
        for(int j=0;j<cols;j++,data++)
            if(*data!='*')s.push_back(*data);
    for(int i=0;i<rows-1;i++){
        int j=((i+1)%h)?i+1:rows-1;
        *out++=distance_to(seq[i],seq.back());
        *out++=int(seq[i].size())-int(seq.back().size());
        *out++=distance_to(seq[i],seq[j]);
    }
}
