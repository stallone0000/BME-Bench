#include <bits/stdc++.h>
using namespace std;
// Independent inverse-neighborhood assignment using exact forward words.
int main(){
    int B,Q,L; if(!(cin>>B>>Q>>L)) return 1;
    ifstream f("src/scores");
    string row,alphabet;
    getline(f,row);
    for(char c:row) if(isalpha(c)) alphabet+=c;
    map<char,map<char,int>> cost;
    for(char c:alphabet){
        char x; f>>x;
        for(char k:alphabet) f>>cost[x][k];
    }
    unordered_map<string,vector<int>> postings;
    for(int i=0;i<B;i++){
        string s;cin>>s;
        for(int j=4;j<s.size();j++){
            auto w=s.substr(j-4,5);
            if(w.find('*')==w.npos) postings[w].push_back(i);
        }
    }
    for(int i=0;i<Q;i++){
        int D;string s;cin>>D>>s;
        vector<int> count(B);
        for(int j=4;j<s.size();j++){
            auto w=s.substr(j-4,5);
            set<int> found;
            auto visit=[&](auto&& visit,int p,int left)->void{
                if(p==5){
                    auto it=postings.find(w);
                    if(it!=postings.end()) found.insert(it->second.begin(),it->second.end());
                    return;
                }
                char x=w[p];
                for(char k:alphabet){
                    int rem=left-cost[k][k]+cost[k][x];
                    if(rem>=0){w[p]=k;visit(visit,p+1,rem);}
                }
                w[p]=x;
            };
            visit(visit,0,L);
            for(int b:found) count[b]++;
        }
        for(int b=0;b<B;b++) if(100*count[b]>=D*(s.size()-4)) cout<<i<<" "<<b<<"\n";
    }
}
