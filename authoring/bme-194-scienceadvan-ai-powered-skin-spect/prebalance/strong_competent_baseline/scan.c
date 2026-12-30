// Forward scan in detector coordinates, then reverse the two memory recurrences.
#include <math.h>
enum { K = 100, SPLIT = 46 };
static int clamp(int i, int n) {return i<0?0:(i<n?i:n-1);}

double evaluate(int h, int w, double turn, double width, double lag, double survival,
                const double *restrict image, const double *restrict motion,
                const double *restrict gain, const double *restrict data,
                const double *restrict weight, const double *restrict psf,
                const double *restrict persistence, const double *restrict glow,
                const double *restrict offset,
                double *restrict grad, double *restrict translation, double *restrict lamp) {
    double cost = 0;
    for(int y=0; y<h; ++y) {
        double line[2*w][K], flux[2*w][K], derivative[2*w][K], state[K]={0};
        double slope[2*w], z=0, frac[2*w][2], lever[2*w][2];
        int lo[2*w][2], hi[2*w][2];
        for(int r=0; r<2*w; ++r) for(int arm=0;arm<2;++arm) {
            int n=r>=w, x=r%w;
            double u = y + arm*offset[r];
            lever[r][arm]=2*u/(h-1)-1;
            double v = u + n*(motion[x]+lever[r][arm]*motion[w+x]);
            int i = (int)floor(v);
            frac[r][arm] = v-i;
            int a = lo[r][arm] = ((n*h+clamp(i,h))*w+x)*K;
            int b = hi[r][arm] = ((n*h+clamp(i+1,h))*w+x)*K;
            for(int k=arm?SPLIT:0;k<(arm?K:SPLIT);++k)
                line[r][k]=image[a+k]+frac[r][arm]*(image[b+k]-image[a+k]);
        }
        for(int t=0; t<2*w; ++t) {
            int n=t>=w, x=n ? 2*w-1-t:t, row=n*w+x;
            int idx=((n*h+y)*w+x)*K;
            const double *kernel=psf+row*5*K;
            int a=n*w+clamp(x-2,w), b=n*w+clamp(x-1,w);
            int c=n*w+clamp(x+1,w), d=n*w+clamp(x+2,w);
            if(t==w) {
                for(int k=0;k<K;++k) state[k]*=turn;
                z*=survival;
            }
            for(int k=0;k<K;++k) {
                double r=kernel[k]*line[a][k]+kernel[K+k]*line[b][k]+kernel[2*K+k]*line[row][k]
                    +kernel[3*K+k]*line[c][k]+kernel[4*K+k]*line[d][k];
                flux[row][k]=gain[idx+k]*r;
                state[k]=state[k]*persistence[k]+(1-persistence[k])*(flux[row][k]+glow[k]*z);
                double e=(state[k]-data[idx+k])*weight[idx+k];
                double u=1/(1+e*e/(width*width));
                derivative[row][k]=e*weight[idx+k]*u*u;
                cost+=.5*e*e*u;
            }
            double m=0;
            for(int k=0;k<SPLIT;++k) m+=flux[row][k];
            m/=SPLIT;
            double sat=1/(1+m/400);
            z=lag*z+(1-lag)*m*sat;
            slope[row]=(1-lag)*sat*sat/SPLIT;
        }
        for(int k=0;k<K;++k) state[k]=0;
        double adj[2*w][K], dz=0;
        for(int i=0;i<2*w;++i) for(int k=0;k<K;++k) adj[i][k]=0;
        for(int t=2*w-1;t>=0;--t) {
            int n=t>=w, x=n ? 2*w-1-t:t, row=n*w+x;
            int idx=((n*h+y)*w+x)*K;
            double prev=lag*dz;
            for(int k=0;k<K;++k) {
                double g=derivative[row][k]+state[k];
                state[k]=g*persistence[k];
                g*=1-persistence[k];
                prev+=glow[k]*g;
                if(k<SPLIT) g+=dz*slope[row];
                lamp[row*K+k]+=g*flux[row][k];
                derivative[row][k]=g*gain[idx+k];
            }
            dz=prev;
            if(t==w) {
                for(int k=0;k<K;++k) state[k]*=turn;
                dz*=survival;
            }
            for(int j=0;j<5;++j) {
                int dest=n*w+clamp(x+j-2,w);
                for(int k=0;k<K;++k) adj[dest][k]+=derivative[row][k]*psf[(row*5+j)*K+k];
            }
        }
        for(int r=0;r<2*w;++r) for(int arm=0;arm<2;++arm) {
            int a=lo[r][arm], b=hi[r][arm];
            double g=0;
            for(int k=arm?SPLIT:0;k<(arm?K:SPLIT);++k) {
                g+=adj[r][k]*(image[b+k]-image[a+k]);
                grad[a+k]+=adj[r][k]*(1-frac[r][arm]);
                grad[b+k]+=adj[r][k]*frac[r][arm];
            }
            if(r>=w) {
                translation[r-w]+=g;
                translation[r]+=g*lever[r][arm];
            }
        }
    }
    return cost;
}
