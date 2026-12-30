#include "types.hpp"
using namespace std;
// Standalone CPU implementation reporting both observables with no warp boundaries.
struct Moment { double p=0,c=0; };
Moment operator+(Moment a,Moment b){return {a.p+b.p,a.c+b.c};}
Moment operator*(Moment a,double v){return {a.p*v,a.c*v};}
Moment gap(Moment a,double v){return {a.p*v,(a.c+a.p)*v};}
struct Cell {Moment m,i,d;};
int main(){
    Panel p;
    while(p.load(cin)) for(auto& r:p.reads) for(auto& h:p.hap){
        vector<Cell> col(r.m+1);
        Moment total;
        for(char y:h){
            Cell prev{}; prev.d.p=1;
            for(int k=0;k<r.m;k++){
                auto prob=[&](auto q){return pow(10.,-q[k]/10.);};
                double u=prob(r.ins),v=prob(r.del),e=prob(r.gap),q=prob(r.q);
                double em=(y=='N'||r.seq[k]=='N'||y==r.seq[k])?1-q:q/3;
                auto cur=col[k+1];
                col[k+1]={(prev.m*(1-u-v)+(prev.i+prev.d)*(1-e))*em,
                          col[k].m*u+gap(col[k].i,e),cur.m*v+gap(cur.d,e)};
                prev=cur;
            }
            total=total+col.back().m+col.back().i;
        }
        cout<<log10(total.p/h.size())<<" "<<total.c/total.p<<endl;
    }
}
