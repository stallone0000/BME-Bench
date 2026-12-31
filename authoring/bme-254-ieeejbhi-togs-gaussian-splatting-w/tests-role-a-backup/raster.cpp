#include <algorithm>
#include <cmath>

// Unit radiance. Accumulate transmission in primitive order on the detector.
extern "C" void raster(int frames,int n,int side,const double *uv,
                       const double *cov,const double *inv,const double *opacity,double *dst) {
    for (int f=0; f<frames; ++f,dst+=side*side) {
        for (int i=0; i<n; ++i,uv+=2,cov+=4,inv+=4,++opacity) {
            const double rx=5*sqrt(cov[0]), ry=5*sqrt(cov[3]);
            const int first=std::max(0,int(floor(uv[0]-rx)));
            const int last=std::min(side-1,int(ceil(uv[0]+rx)));
            const int top=std::max(0,int(floor(uv[1]-ry)));
            const int bottom=std::min(side-1,int(ceil(uv[1]+ry)));
            for(int v=top;v<=bottom;v++)
                for(int u=first;u<=last;u++) {
                    const double x=u-uv[0], y=v-uv[1];
                    const double q=inv[0]*(x*x)+inv[3]*(y*y)+2*inv[1]*x*y;
                    if(q<=25) dst[v*side+u]*=1-(*opacity)*exp(-.5*q);
                }
        }
    }
}
