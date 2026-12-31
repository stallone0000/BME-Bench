func Identify(m *cornea.Model,b Batch) []Estimate {
 result:=make([]Estimate,len(b.Samples))
 for i:=range result { result[i].T=make([]float64,len(b.Pressure)) }
 // Spatial coordinates refer to the original mesh at all pressure levels.
 for j,pressure:=range b.Pressure {
   field:=m.Clone()
   field.Md.P=pressure*cornea.MMHG
   _,res:=field.Md.Solve(field.X,40,1e-7)
   if !(res<1e-5){panic("shell failed to balance")}
   for i,s:=range b.Samples {
     result[i].T[j]=apexTension(field,field.X,s.X,s.Y)
   }
 }
 jobs:=make(chan int)
 done:=make(chan bool,2)
 for w:=0;w<2;w++{
   go func(){
    for i:=range jobs{
      est:=&result[i]
      v:=fit(b.Force,b.Samples[i].Depth,est.T)
      est.Local,est.Membrane,est.Fast,est.Slow=v[0],v[1],v[2],v[3]
      membrane:=v[1]*math.Pow(est.T[len(b.Force)]/.01,NIb)
      est.EHZ,est.CIT,_=indentVE([]niComp{{v[0]*.001,NIgLoc,v[2]},{membrane*.001,NIgMem,v[3]}})
    }
    done<-true
   }()
 }
 for i:=range result{jobs<-i}
 close(jobs)
 <-done
 <-done
 return result
}
