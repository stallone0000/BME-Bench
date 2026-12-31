package sim

import (
 "math"
 "testing"
)

func TestProbeDerivative(t *testing.T){
 worst:=0.0
 fs,y:=make([]float64,192),make([]float64,192)
 for i:=range fs{fs[i]=5*float64(min(i+1,40))}
 for _,p:=range []params{{8,93,13,59},{18,60,25,128},{14,75,17,96}}{
  for _,v:=range []float64{.002,.01,.022}{
   base,plus,minus:=make([]row,192),make([]row,192),make([]row,192)
   evaluate(fs,y,v,p,base)
   for k:=range p{
    a,b:=p,p
    a[k]*=math.Exp(1e-5)
    b[k]*=math.Exp(-1e-5)
    evaluate(fs,y,v,a,plus)
    evaluate(fs,y,v,b,minus)
    for i,x:=range base{
     worst=math.Max(worst,math.Abs(x[k+1]-(minus[i][0]-plus[i][0])/2e-5))
    }
   }
  }
 }
 t.Logf("max absolute discrepancy in um per log unit %.10g",worst)
 if worst>1e-6{t.Fatal(worst)}
}
