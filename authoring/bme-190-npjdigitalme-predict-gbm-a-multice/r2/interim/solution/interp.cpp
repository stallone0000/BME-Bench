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

static inline double sample(int ny, int nz, const double *coeff, const int *n,
                            const double *p, double *grad) {
    double a[4],b[4],c[4],da[4],db[4],dc[4];
    int x=weights(p[0],n[0]+12,a,da);
    int y=weights(p[1],ny,b,db);
    int z=weights(p[2],nz,c,dc);
    double v=0,gx=0,gy=0,gz=0;
    for(int j=0;j<4;j++){
        double h=0,hy=0,hz=0;
        for(int k=0;k<4;k++){
            const double *r=coeff+(((x+j)*ny+y+k)*nz+z);
            double w=0,d=0;
            for(int l=0;l<4;l++){w+=r[l]*c[l]; d+=r[l]*dc[l];}
            h+=w*b[k]; hy+=w*db[k]; hz+=d*b[k];
        }
        v+=a[j]*h; gx+=da[j]*h; gy+=a[j]*hy; gz+=a[j]*hz;
    }
    grad[0]=gx; grad[1]=gy; grad[2]=gz;
    return v;
}

// Differentiate the full scanner -> anatomy -> tissue composition.
// Each pose row holds t, gain change, then the row-major rotation.
extern "C" double loss(int nx,int ny,int nz,int count,double scale,
    const double *h,const double *centre,const double *coeff,const int *indices,
    const double *data,const double *pose,const double *field,double *df,
    double *dp,double *pred) {
    int n[]={nx,ny,nz}, N=nx*ny*nz, stride[]={ny*nz,nz,1};
    double total=0;
    for(int i=0;i<count;i++){
        const int *id=indices+i*3;
        int l=id[0]*stride[0]+id[1]*nz+id[2];
        const double *B=field+5*N;
        for(int m=0;m<2;m++){
            int packet=4*m+id[2-m]%4;
            const double *r=pose+13*packet;
            double *dr=dp+13*packet;
            double sign=1-2*m, u[3], q[3], f[3], p[3], g[3]={};
            int base=0;
            for(int d=0;d<3;d++) u[d]=id[d]*h[d]-centre[d];
            u[0]+=sign*B[l];
            for(int d=0;d<3;d++){
                q[d]=centre[d]+r[d];
                for(int j=0;j<3;j++) q[d]+=r[4+d*3+j]*u[j];
                double a=std::clamp(q[d]/h[d],0.,n[d]-1.);
                int lo=std::min(int(a),n[d]-2);
                f[d]=a-lo;
                base+=lo*stride[d];
            }
            int corner[8];
            double weights[8], D[3][3]={};
            for(int k=0;k<8;k++){
                double x=(k&1)?f[0]:1-f[0], y=(k&2)?f[1]:1-f[1], z=(k&4)?f[2]:1-f[2];
                corner[k]=base+(k&1)*stride[0]+((k>>1)&1)*nz+(k>>2);
                weights[k]=x*y*z;
                for(int d=0;d<3;d++){
                    double v=field[d*N+corner[k]];
                    g[d]+=v*weights[k];
                    D[d][0]+=v*y*z*((k&1)?1:-1);
                    D[d][1]+=v*x*z*((k&2)?1:-1);
                    D[d][2]+=v*x*y*((k&4)?1:-1);
                }
            }
            for(int d=0;d<3;d++) p[d]=(q[d]+g[d])/h[d]+6.;
            double grad[3];
            double intensity=sample(ny+12,nz+12,coeff+m*(nx+12)*(ny+12)*(nz+12),n,p,grad);
            int left=std::max(0,l-stride[0]),right=std::min(N-1,l+stride[0]);
            double slope=sign/(2*h[0]);
            double density=1+slope*(B[right]-B[left]);
            double bias=1+.04*field[(3+m)*N+l], shutter=1+r[3];
            double gain=bias*shutter*density;
            pred[2*i+m]=intensity*gain;
            double residual=intensity*gain-data[2*i+m];
            double root=std::sqrt(1+residual*residual/(scale*scale));
            total+=scale*scale*(root-1);
            double w=residual/root;
            df[(3+m)*N+l]+=.04*intensity*w*shutter*density;
            dr[3]+=w*intensity*bias*density;
            double mass=w*intensity*bias*shutter*slope;
            df[5*N+right]+=mass;
            df[5*N+left]-=mass;
            for(int d=0;d<3;d++){
                grad[d]*=gain*w/h[d];
                for(int k=0;k<8;k++) df[d*N+corner[k]]+=weights[k]*grad[d];
            }
            for(int j=0;j<3;j++){
                double b=grad[j];
                if(q[j]>0 && q[j]<(n[j]-1)*h[j])
                    for(int d=0;d<3;d++) b+=grad[d]*D[d][j]/h[j];
                dr[j]+=b;
                for(int d=0;d<3;d++) dr[4+3*j+d]+=b*u[d];
                df[5*N+l]+=sign*b*r[4+3*j];
            }
        }
    }
    return total;
}
