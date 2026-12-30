// Evaluate the detector objective and propagate its adjoint to both
// pre-motion spectra and the vertical displacement of each return line.
#include <math.h>
enum { K = 100 };
static int clamp(int i, int n) {return i<0?0:(i<n?i:n-1);}

double evaluate(int h, int w, double turn, double width,
                const double *restrict image, const double *restrict displacement,
                const double *restrict gain, const double *restrict data,
                const double *restrict weight, const double *restrict psf,
                const double *restrict persistence,
                double *restrict grad, double *restrict motion, double *restrict lamp) {
    double cost = 0;
    for(int y=0; y<h; ++y) {
        double line[2*w][K], returned[2*w][K], derivative[2*w][K], state[K]={0};
        int lo[w], hi[w];
        double f[w];
        for(int x=0; x<w; ++x) {
            double v = y + displacement[x];
            int i = (int)floor(v);
            f[x] = v-i;
            lo[x] = ((h+clamp(i,h))*w+x)*K;
            hi[x] = ((h+clamp(i+1,h))*w+x)*K;
            for(int k=0; k<K; ++k) {
                line[x][k] = image[(y*w+x)*K+k];
                double a=image[lo[x]+k], b=image[hi[x]+k];
                line[w+x][k] = a + f[x]*(b-a);
            }
        }
        for(int t=0; t<2*w; ++t) {
            int n=t>=w, x=n ? 2*w-1-t:t, row=n*w+x;
            int offset=((n*h+y)*w+x)*K;
            const double *kernel=psf+row*5*K;
            int a=n*w+clamp(x-2,w), b=n*w+clamp(x-1,w);
            int c=n*w+clamp(x+1,w), d=n*w+clamp(x+2,w);
            if(t==w) for(int k=0;k<K;++k) state[k]*=turn;
            for(int k=0;k<K;++k) {
                double r=kernel[k]*line[a][k]+kernel[K+k]*line[b][k]+kernel[2*K+k]*line[row][k]
                    +kernel[3*K+k]*line[c][k]+kernel[4*K+k]*line[d][k];
                returned[row][k]=gain[offset+k]*r;
                state[k]=state[k]*persistence[k]+returned[row][k];
                double e=(state[k]-data[offset+k])*weight[offset+k];
                // Geman-McClure loss, with continuation on the scale.
                double u=1/(1+e*e/(width*width));
                derivative[row][k]=e*weight[offset+k]*u*u;
                cost+=.5*e*e*u;
            }
        }
        for(int k=0;k<K;++k) state[k]=0;
        double adj[2*w][K];
        for(int i=0;i<2*w;++i) for(int k=0;k<K;++k) adj[i][k]=0;
        for(int t=2*w-1;t>=0;--t) {
            int n=t>=w, x=n ? 2*w-1-t:t, row=n*w+x;
            int offset=((n*h+y)*w+x)*K;
            for(int k=0;k<K;++k) {
                double g=derivative[row][k]+state[k];
                state[k]=g*persistence[k];
                lamp[x*K+k]+=g*returned[row][k];
                derivative[row][k]=g*gain[offset+k];
            }
            if(t==w) for(int k=0;k<K;++k) state[k]*=turn;
            for(int j=0;j<5;++j) {
                int dest=n*w+clamp(x+j-2,w);
                for(int k=0;k<K;++k) adj[dest][k]+=derivative[row][k]*psf[(row*5+j)*K+k];
            }
        }
        for(int x=0; x<w; ++x) {
            double g=0;
            for(int k=0;k<K;++k) {
                grad[(y*w+x)*K+k]=adj[x][k];
                g+=adj[w+x][k]*(image[hi[x]+k]-image[lo[x]+k]);
                grad[lo[x]+k]+=adj[w+x][k]*(1-f[x]);
                grad[hi[x]+k]+=adj[w+x][k]*f[x];
            }
            motion[x]+=g;
        }
    }
    return cost;
}
