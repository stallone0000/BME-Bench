// Independent full-panel minimum edit alignment. No seed index or driver.
#include <bits/stdc++.h>
using namespace std;
string rc(string s) {
    reverse(s.begin(),s.end());
    for(char& c:s) c=string("TGCAN")[string("ACGTN").find(c)];
    return s;
}
pair<int,string> align_end(string r,string q) {
    int n=q.size(),m=r.size();
    vector<vector<int>> d(n+1,vector<int>(m+1,100000));
    vector<string> p(n+1,string(m+1,'M'));
    d[0][0]=0;
    for(int i=1;i<=n;i++) for(int j=max(1,i-8);j<=min(m,i+8);j++) {
        d[i][j]=d[i-1][j-1]+(q[i-1]!=r[j-1] && !(q[i-1]=='T' && r[j-1]=='C'));
        if(i==n && j==m) continue;
        if(d[i][j]>d[i-1][j]+1) d[i][j]=d[i-1][j]+1,p[i][j]='I';
        if(d[i][j]>d[i][j-1]+1) d[i][j]=d[i][j-1]+1,p[i][j]='D';
    }
    string s;
    for(int i=n,j=m;i+j;) {
        char c=p[i][j]; s+=c;
        i-=c!='D'; j-=c!='I';
    }
    reverse(s.begin(),s.end());
    return {d[n][m],s};
}
int main() {
    int m,n,l;
    while(cin>>m>>n>>l) {
        double a;
        for(int j=0;j<7;j++) cin>>a;
        vector<string> ref(2*m);
        for(int i=0;i<2*m;i+=2) {
            cin>>a>>ref[i];
            ref[i+1]=rc(ref[i]);
        }
        while(n--) {
            string x,y,q;
            cin>>x>>q>>y>>q;
            y=rc(y);
            int best=INT_MAX;
            string line;
            for(int i=0;i<2*m;i++) {
                auto left=align_end(ref[i].substr(0,l),x);
                auto right=align_end(ref[i].substr(ref[i].size()-l),y);
                if(left.first+right.first<best) {
                    best=left.first+right.first;
                    line=to_string(i)+" "+left.second+" "+right.second;
                }
            }
            cout<<1<<"\n"<<line<<"\n";
        }
    }
}
