#pragma once
#include <algorithm>
#include <array>
#include <cmath>

// Fixed research phantom ABI. Masses in mg (gut), mg/kg (glucose),
// pmol/kg (insulin). Remote excess insulin in pmol/L. Time in minutes.
namespace phys {
using State = std::array<double,13>;
constexpr double V=1.86, BW=70, G0=125*V, T0=(.065*G0-1.45)/.085;
constexpr State initial{0,0,0,G0,T0,0,0,0,0,0,0,0,G0};
// D1 D2 D3 Gp Gt x1 x2 x3 Ip Il Isc1 Isc2 Gsc
// Prescribed basal infusion factored out analytically from the linear PK system.
// Seven dimensionless patient coefficients, each in [-1,1].
struct Flux {
    double grind, empty, uptake, diss, abs, gain, lag, circ, phase;
    explicit Flux(const double *p):
        grind(.055*std::exp(.48*p[0])), empty(.046*std::exp(.6*p[0])),
        uptake(.061*std::exp(.55*p[1])), diss(.026*std::exp(.55*p[2])),
        abs(.035*std::exp(.46*p[2])), gain(std::exp(.48*p[3])),
        lag(1./(11+5*p[4])), circ(.27*p[5]), phase(.27*p[6]) {}
    State rate(const State &z, double cs, double sn) const {
        auto [a,b,c,g,t,x,y,w,i,l,u,v,f]=z;
        const double k=empty*(.48+.52/(1+std::pow((a+b)/33000,2)));
        const double s=gain*(1+circ*cs+phase*sn);
        const double liver=std::max(0.,2.45-.008*(g-G0)-.008*s*w);
        const double use=(1.45*(225+T0)/T0+.059*s*x)*t/(225+t);
        const double flow=.065*g-.085*t;
        return {-grind*a,grind*a-k*b,k*b-uptake*c,
            liver+.86*uptake*c/BW-1-flow-.002*std::max(0.,g-180*V),
            flow-use,.038*(i/.055-x),.055*(i/.055-y),.055*(y-w),
            -.49*i+.19*l+.005*u+abs*v,.22*i-.36*l,
            -(.005+diss)*u,diss*u-abs*v,(g-f)*lag};
    }
};
}
