// Cubic B-spline value and spatial derivatives at follow-up samples.
#include <cmath>
#include <algorithm>

static inline int weights(double x, int n, double* w, double* dw) {
    x = std::clamp(x,1.,n-2.0001);
    int a = int(x);
    double t=x-a, s=1-t;
    w[0]=s*s*s/6; w[3]=t*t*t/6;
    w[1]=(4-6*t*t+3*t*t*t)/6; w[2]=1-w[0]-w[1]-w[3];
    dw[0]=-.5*s*s; dw[3]=.5*t*t;
    dw[1]=-2*t+1.5*t*t; dw[2]=-dw[0]-dw[1]-dw[3];
    return a-1;
}

extern "C" void cubic(int n,int nx,int ny,int nz,const double* coeff,
                       const double* pos,double* result) {
    for(int i=0;i<n;i++){
        for(int m=0;m<2;m++){
            double a[4],b[4],c[4],da[4],db[4],dc[4];
            int x=weights(pos[6*i+3*m],nx,a,da);
            int y=weights(pos[6*i+3*m+1],ny,b,db);
            int z=weights(pos[6*i+3*m+2],nz,c,dc);
            double v=0,gx=0,gy=0,gz=0;
            for(int j=0;j<4;j++){
                double h=0,hy=0,hz=0;
                for(int k=0;k<4;k++){
                    const double *r=coeff+(((m*nx+x+j)*ny+y+k)*nz+z);
                    double w=0,d=0;
                    for(int l=0;l<4;l++){w+=r[l]*c[l]; d+=r[l]*dc[l];}
                    h+=w*b[k]; hy+=w*db[k]; hz+=d*b[k];
                }
                v+=a[j]*h; gx+=da[j]*h; gy+=a[j]*hy; gz+=a[j]*hz;
            }
            double* out=result+8*i+4*m;
            out[0]=v; out[1]=gx; out[2]=gy; out[3]=gz;
        }
    }
}
