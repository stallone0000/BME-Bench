#include <algorithm>
#include <cstring>
#include "model.hpp"
using namespace std;

static bool linear(double a[15][16], double *dx) {
    for (int j=0;j<15;j++) {
        int p=j;
        for (int i=j+1;i<15;i++) if(abs(a[i][j])>abs(a[p][j])) p=i;
        if(abs(a[p][j])<1.e-13) return false;
        if(p!=j) for(int k=j;k<=15;k++) swap(a[p][k],a[j][k]);
        double inv=1./a[j][j];
        for(int i=j+1;i<15;i++) {
            double c=a[i][j]*inv;
            if(c!=0) for(int k=j+1;k<=15;k++) a[i][k]-=c*a[j][k];
        }
    }
    for(int j=14;j>=0;j--) {
        double s=a[j][15];
        for(int k=j+1;k<15;k++) s-=a[j][k]*dx[k];
        dx[j]=s/a[j][j];
        if(!isfinite(dx[j])) return false;
    }
    return true;
}
static bool advance(double t, double dt,const Params &p, const double *prev,double *x) {
    copy_n(prev,15,x);
    double a[15][16],f[15],o[16],d[15],g[15];
    for(int iter=0;iter<20;iter++) {
        model(t,x,p,f,o);
        double err=0;
        for(int j=0;j<15;j++) {
            double r=j<4 ? f[j] : prev[j]-x[j]+dt*f[j];
            if(!isfinite(r)) return false;
            err=max(err,abs(r));
            a[j][15]=-r;
        }
        if(err<2.e-9) return true;
        for(int j=0;j<15;j++) {
            double h=1.e-7*max(1.,abs(x[j])), old=x[j];
            x[j]=old+h;
            model(t,x,p,g,o);
            x[j]=old;
            for(int i=0;i<15;i++)
                a[i][j]=i<4 ? (g[i]-f[i])/h : dt*(g[i]-f[i])/h-(i==j);
        }
        if(!linear(a,d)) return false;
        for(int j=0;j<15;j++) x[j]+=d[j];
    }
    return false;
}
