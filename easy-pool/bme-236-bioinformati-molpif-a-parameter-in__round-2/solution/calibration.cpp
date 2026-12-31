#include <algorithm>
#include <cmath>
using namespace std;

// Robust local regression of all standard channels. A channel can lose
// individual standards, while service boundaries cut the entire instrument.
struct Fit {
    double offset=0, rate=0, load=0;
    double predict(double t,double z) const { return offset+rate*t+load*z; }
};
extern "C" void calibrate(int n, double *level, double *standard, double *noise, double *out){
    Fit model[15][15][16];
    double optimal[15]={};
    int last[15]={};
    const int span=3;
    for(int end=span;end<=n;end++){
        optimal[end]=INFINITY;
        for(int beg=0;beg+span<=end;beg++){
            if(beg && beg<span)continue;
            double cost=optimal[beg]+100.;
            double mid=.5*(beg+end-1);
            for(int ch=0;ch<16;ch++){
                auto &line=model[beg][end][ch];
                double unit=ch<3?1.:3.5;
                for(int pass=0;pass<8;pass++){
                    double a=1.5,b=0,c=0,d=80,e=0,f=3,x=0,y=0,z=0;
                    for(int i=beg;i<end;i++)for(int j=0;j<8;j++){
                        int k=(8*i+j)*16+ch;
                        if(!noise[k])continue;
                        double t=i-mid,v=level[i*9+j],obs=standard[k]/unit,s=unit/noise[k];
                        double err=(obs-line.predict(t,v))*s;
                        double r=err*err;
                        if(pass==7){
                            cost+=min(r,12.);
                            continue;
                        }
                        // Anneal the influence of large residuals.
                        double w=s*s;
                        if(pass>0)w/=1.+(pass<3?r/10.:r*r/65.);
                        a+=w; b+=w*t; c+=w*v; d+=w*t*t; e+=w*t*v; f+=w*v*v;
                        x+=w*obs; y+=w*obs*t; z+=w*obs*v;
                    }
                    if(pass==7)break;
                    d-=b*b/a; e-=b*c/a; f-=c*c/a; y-=b*x/a; z-=c*x/a;
                    line.load=(z-e*y/d)/(f-e*e/d);
                    line.rate=(y-e*line.load)/d;
                    line.offset=(x-b*line.rate-c*line.load)/a;
                }
                cost+=1.5*line.offset*line.offset+80*line.rate*line.rate+3*line.load*line.load;
            }
            if(cost<optimal[end]){optimal[end]=cost;last[end]=beg;}
        }
    }
    for(int end=n;end;end=last[end]){
        int beg=last[end];
        for(int i=beg;i<end;i++)for(int ch=0;ch<16;ch++)
            out[i*16+ch]=(ch<3?1.:3.5)*model[beg][end][ch].predict(i-.5*(beg+end-1),level[9*i+8]);
    }
}
