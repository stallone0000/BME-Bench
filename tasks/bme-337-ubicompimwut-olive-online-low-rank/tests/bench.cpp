#include "trainer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>
#include <sys/wait.h>
using namespace assist;
using namespace std;
constexpr double tau=6.283185307179586;
using Modes=array<double,16>;
struct Stress {
    double inertia, drag, stiffness, motor, delay, emg, artifact, noise, drift, asym, rate, load;
};
constexpr Stress suite[] = {
    {.31,5,39,.42,2,4,.07,1,1,1,1,1},
    {.43,6,45,.27,5,6,.07,1,1,1,.95,1},
    {.28,4,36,.37,3,9,.14,1,1,1,1,1},
    {.34,5,39,.45,1,3,.32,1.6,1,1,1,1},
    {.38,5,47,.36,3,5,.12,1.3,2,1,1,1},
    {.32,6,44,.31,4,6,.09,1,1,1.36,1,1},
    {.28,4,33,.38,3,5,.12,1,1,1,1.14,1},
    {.37,5,43,.29,4,7,.13,1,1,1,.89,1.3},
    {.41,7,51,.36,2,4,.13,1.7,1,1,1,1},
    {.26,3.8,32,.51,1,7,.16,1,1.6,1,1,1},
    {.32,5,42,.30,4,8,.25,1.4,1,1.2,1.08,1},
    {.36,5,42,.35,3,5,.18,1.1,1.4,1,1,1.55}
};
struct Stats {
    double val[6]{}, count[6]{};
    void add(int i,double x) { val[i]+= i==5?x:x*x; count[i]++; }
    void print() const {
        for(int i=0;i<6;i++) printf("%.10f%c",i==5?val[i]/count[i]:sqrt(val[i]/count[i]),i==5?'\n':' ');
        fflush(stdout);
    }
};
struct Wire {
    FILE *to,*from;
    pid_t pid;
    Wire() {
        int a[2],b[2];
        if(pipe(a)||pipe(b)||(pid=fork())<0) exit(2);
        if(!pid) {
            dup2(a[0],0); dup2(b[1],1);
            close(a[0]);close(a[1]);close(b[0]);close(b[1]);
            execl("./controller","controller",nullptr);
            _exit(3);
        }
        close(a[0]); close(b[1]);
        to=fdopen(a[1],"wb"); from=fdopen(b[0],"rb");
    }
    void reset() {
        Preview p{};
        fwrite(&p,sizeof p,1,to);
    }
    Update ask(Preview p,const vector<Tick>& last) {
        fwrite(&p,sizeof p,1,to);
        if(!last.empty()) fwrite(last.data(),sizeof(Tick),last.size(),to);
        fflush(to);
        Update u;
        if(fread(&u,sizeof u,1,from)!=1 || u.rank<4 || u.rank>16 || u.rank%4) exit(4);
        double norm=0;
        for(int j=0;j<16;j++) {
            double g=u.gains[j];
            if(!isfinite(g)||(j>=u.rank && g!=0)) exit(5);
            norm+=g*g;
        }
        if(norm>78.125) exit(6);
        return u;
    }
    void finish() {
        fclose(to);
        int s;
        if(fgetc(from)!=EOF || waitpid(pid,&s,0)!=pid || s) exit(7);
    }
};
struct Limb {
    double x=0,v=0,y=0,cmd=0,d1=0,queue[32]{},eff[32]{};
    double m,c,k,b,gain,scale;
    int lag,emg;
};
void walk(Wire& wire,Stats& stats,Stress r,int seed,int subject) {
    mt19937 rng(seed);
    normal_distribution<double> gaussian;
    auto z=[&]{return gaussian(rng);};
    auto sym=[&]{return 2.*rng()/rng.max()-1;};
    Limb legs[2];
    for(int l=0;l<2;l++) {
        auto& a=legs[l];
        a.m=r.inertia*(1+.08*sym()); a.c=r.drag*(1+.08*sym()); a.k=r.stiffness*(1+.08*sym());
        a.b=r.motor+.04*sym(); a.lag=int(r.delay)+int(rng()%2);
        a.gain=10+3*sym(); a.emg=int(r.emg)+int(rng()%2);
        a.scale= l==subject%2 ? r.asym : 1/r.asym;
    }
    // Wearer-specific flexion/extension moments and sensitivity to external loading.
    Modes rest[4]{},slope[4]{},fatigue{},offset{};
    const double amp[4][4]={{2.55,.74,.14,.06},{3.25,1.6,.93,.6},
                             {2.95,1.18,.58,.12},{2.75,1.34,1.05,.82}};
    for(int t=0;t<4;t++) for(int h=0;h<4;h++) {
        double phi=tau*sym(),psi=tau*sym();
        for(int l=0;l<2;l++) {
            double phase=phi+l*(tau/2*(h+1)+.42*sym());
            double beta=psi+l*(tau/2*(h+1)+.58*sym());
            double scale=amp[t][h]*(1+.13*sym())*legs[l].scale;
            int j=4*h+2*l;
            rest[t][j]=scale*cos(phase); rest[t][j+1]=scale*sin(phase);
            slope[t][j]=scale*.56*cos(beta); slope[t][j+1]=scale*.56*sin(beta);
        }
    }
    // Voluntary changes in range and timing can mimic tracking deflection.
    double gait[4][2][2];
    for(auto& pattern:gait) for(auto& side:pattern) for(double& angle:side) angle=tau*sym();
    wire.reset();
    Policy policy;
    RewardShaper shaper;
    SensorProcessor processor;
    VectorXf history=VectorXf::Zero(HISTORY_DIM);
    vector<Tick> previous;
    Modes old{};
    double reward=.37;
    bool seen[4]{};
    int consecutive=0;
    int clock=0,prior=-1,bout=0,remain=0,terrain=0;
    array<int,4> order={0,1,2,3};
    double level=0;
    for(int n=0;n<96;n++) {
        if(!remain) {
            consecutive=0;
            if(bout%4==0) {
                do shuffle(order.begin(),order.end(),rng); while(order[0]==prior);
            }
            terrain=prior=order[bout%4];
            remain=7+rng()%5;
            level=r.load*sym();
            bout++;
        }
        --remain;
        consecutive++;
        level=clamp(.96*level+.14*z()*r.load,-1.5,1.5);
        int N=clamp(int((101+7*sym()-5*level)/r.rate),76,130);
        Preview p{terrain,N,float(level),float(clamp(.78+.38*reward,.72,.98))};
        Update u=wire.ask(p,previous);
        policy.configure(u.gains,p.gate,u.rank);
        stats.add(5,policy.last_rank());
        previous.resize(N);
        Modes demand{},detail{};
        for(int j=0;j<16;j++) {
            double f=1./(1+j/4);
            fatigue[j]=.973*fatigue[j]+.057*f*r.drift*z();
            offset[j]=.64*offset[j]+.083*f*z();
            demand[j]=rest[terrain][j]+level*slope[terrain][j]+fatigue[j]+offset[j];
        }
        int bad[2];
        for(int& i:bad) i=(sym()+1<2*r.artifact)?int(rng()%2):-1;
        reward=0;
        for(int i=0;i<N;i++,clock++) {
            double w=tau*i/N, fade=.5-.5*cos(.5*tau*min(1.,i/16.));
            VectorXf state=VectorXf::Zero(STATE_DIM);
            double basis[8];
            for(int h=0;h<4;h++) {
                state[2*h]=basis[2*h]=sin((h+1)*w);
                state[2*h+1]=basis[2*h+1]=cos((h+1)*w);
            }
            VectorXf action=policy.forward(state);
            IMUData imu{}; JointData joint{}; EMGData muscle{}; VibrationData vib{};
            double e[2],acc[2],x[2],v[2],cmd[2];
            Tick& tick=previous[i];
            for(int l=0;l<2;l++) {
                auto& a=legs[l];
                double base=(l?-3:3)*basis[0],last=0,need=0;
                for(int h=0;h<8;h++) {
                    int j=4*(h/2)+2*l+h%2;
                    last+=old[j]*basis[h]; need+=demand[j]*basis[h];
                }
                cmd[l]=fade*(action[l]-base)+(1-fade)*last;
                action[l]=cmd[l]+base;
                double d=cmd[l]-a.cmd;
                if(abs(action[l])>16 || abs(d)>2.25 || !isfinite(d)) exit(8);
                stats.add(4,d-a.d1);
                a.cmd=cmd[l]; a.d1=d;
                a.queue[clock%32]=cmd[l];
                a.y+=a.b*(a.queue[(clock+32-a.lag)%32]-a.y);
                e[l]=need-a.y;
                if(seen[terrain]) stats.add(0,e[l]);
                if(consecutive>=3) stats.add(1,e[l]*need<0 ? e[l] : 0.);
                for(int h=4;h<8;h++) detail[4*(h/2)+2*l+h%2]+=2.*e[l]*basis[h]/N;
                a.eff[clock%32]=e[l];
                double effort=a.gain*(1+.16*sin(.08*n+l))*a.eff[(clock+32-a.emg)%32];
                for(int k=0;k<4;k++) {
                    double em=16+4*sin(w*2)+max(0.,(k%2?-1:1)*effort)+2.4*r.noise*z();
                    if(k/2==bad[l] && i>N/4 && i<3*N/4) em+=45*(1+sin(3*w+k*2));
                    muscle.ch[4*l+k]=max(0.,em);
                }
                tick.motor[l]=a.y+.018*z(); tick.command[l]=cmd[l];
                x[l]=a.x; v[l]=a.v;
            }
            for(int l=0;l<2;l++) {
                auto& a=legs[l];
                acc[l]=(e[l]-a.c*v[l]-a.k*x[l]-1.15*(v[0]+v[1]))/a.m;
                a.v+=.01*acc[l]; a.x+=.01*a.v;
                double s=l?-1:1;
                double q=.30*s*sin(w)+a.x+.0009*r.noise*z();
                double dq=.30*s*cos(w)*tau*100/N+a.v+.022*r.noise*z();
                double extra=0;
                for(int h=1;h<=2;h++) {
                    double phase=h*w+gait[terrain][l][h-1]+.5*level;
                    double scale=(h==1?.042:.018)*(1+.24*sin(n*.26+l));
                    q+=scale*sin(phase);
                    dq+=scale*(h*tau*100/N)*cos(phase);
                    extra-=scale*pow(h*tau*100/N,2)*sin(phase);
                }
                (l?joint.angle_r:joint.angle_l)=q;
                (l?joint.vel_r:joint.vel_l)=dq;
                auto b=l?imu.accel_r:imu.accel_l;
                b[0]=.18*(acc[l]+extra-.30*s*sin(w)*pow(tau*100/N,2))+.46*r.noise*z();
                b[1]=9.81+.4*cos(w*2)+.12*z(); b[2]=.24*z();
                (l?imu.gyro_r:imu.gyro_l)[2]=dq+.02*z();
                (l?vib.right:vib.left)=abs(.22*z())+max(0.,s*cos(w)-.85)*(6+terrain);
            }
            if(consecutive>=3) stats.add(2,legs[0].v+legs[1].v);
            state=processor.build_state(imu,joint,muscle,vib,Intent(terrain),history);
            history=OnlineTrainer::update_history(history,state);
            tick.reward=shaper.compute(muscle,imu,joint,state,action);
            reward+=tick.reward/N;
            copy_n(state.data(),STATE_DIM,tick.state);
        }
        if(consecutive>=3) for(int j=8;j<16;j++) stats.add(3,detail[j]);
        seen[terrain]=true;
        for(int j=0;j<16;j++) old[j]=double(p.gate)*u.gains[j];
    }
}
int main(int argc,char** argv) {
    Wire wire;
    int seed=atoi(argv[1]);
    for(int i=0;i<12;i++) {
        Stats stats;
        for(int s=0;s<28;s++) walk(wire,stats,suite[i],seed+1009*i+79*s,s);
        stats.print();
    }
    wire.finish();
}
