/* Update one chunk. State layout [episode, backlog, raw buffer, age,
   encoder]. Collapse terminating dwell times before mixing raw buffers. */
#include <string.h>

void dispatch(int B,int Z,int A,int K,int H,int M,int first,
              const double *prev, const double *haz, const double *obs,
              const double *change, const double *stay,
              const double *reports, const int *to, double *out) {
    const int block=A*H*M;
    const int sources=first?1:A;
    double released[sources*M], tmp[H*M];
    for(int b=0;b<B;b++) {
        for(int z=0;z<(first?1:Z);z++) {
            const double *in=prev+(b*Z+z)*block;
            memset(released,0,sizeof released);
            for(int i=0;i<sources;i++) {
                for(int h=0;h<H;h++) {
                    double w=haz[i*H+h];
                    for(int m=0;m<M;m++)
                        released[i*M+m]+=w*in[(i*H+h)*M+m];
                }
            }
            for(int u=0;u<2;u++) {
                const double *sensor=obs+(((b*Z+z)*2+u)*A)*sources;
                for(int j=0;j<A;j++) {
                    memset(tmp,0,sizeof tmp);
                    for(int i=0;i<sources;i++) {
                        double w=change[j*sources+i]*sensor[j*sources+i];
                        if(w==0) continue;
                        for(int m=0;m<M;m++) tmp[m]+=w*released[i*M+m];
                    }
                    if(!first) for(int i=j-j%K;i<j-j%K+K;i++) {
                        double w=stay[j*A+i]*sensor[j*A+i];
                        for(int h=0;h+1<H;h++) {
                            double wh=w*(1-haz[i*H+h]);
                            for(int m=0;m<M;m++)
                                tmp[(h+1)*M+m]+=wh*in[(i*H+h)*M+m];
                        }
                    }
                    const double *lik=reports+((b*2+u)*A+j)*M;
                    const int *dest=to+((z*2+u)*A+j)*M;
                    for(int h=0;h<H;h++) {
                        double *target=out+b*Z*block+(j*H+h)*M;
                        for(int m=0;m<M;m++) target[dest[m]]+=tmp[h*M+m]*lik[m];
                    }
                }
            }
        }
    }
}
