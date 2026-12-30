#include <iostream>
#include <string>
using namespace std;
int main(){
    int m,n,l;
    string token;
    while(cin>>m>>n>>l){
        for(int i=0;i<7+2*m;i++)cin>>token;
        while(n--){
            cout<<1<<"\n0";
            for(int i=0;i<2;i++){
                cin>>token;
                int d=int(token.size())-l;
                string path(min(l,int(token.size())),'M');
                path.insert(l/2,abs(d),d>0?'I':'D');
                cout<<" "<<path;
                cin>>token;
            }
            cout<<"\n";
        }
    }
}
