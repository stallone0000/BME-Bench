func Identify(m *cornea.Model, b Batch) []Estimate {
 out:=make([]Estimate,len(b.Samples))
 for i,s:=range b.Samples {
   p:=s.Depth[0]
   out[i]=Estimate{T:make([]float64,len(b.Pressure)),Local:p[0],Membrane:p[1],Fast:p[2],Slow:p[3]}
 }
 for j,p:=range b.Pressure {
   clone:=m.Clone()
   clone.Md.P=cornea.MMHG*p
   x:=fem.Copy(m.X)
   _,res:=clone.Md.Solve(x,40,1e-7)
   if !(res<1e-5){panic("unbalanced shell")}
   for i,s:=range b.Samples {
     t:=apexTension(clone,x,s.X,s.Y)
     if !(t>0){panic("invalid membrane force")}
     out[i].T[j]=t
     if j==len(b.Pressure)-1 {
       e:=&out[i]
       e.EHZ,e.CIT,_=indentVE([]niComp{
         {e.Local/1000,NIgLoc,e.Fast},
         {e.Membrane*math.Pow(t/0.01,NIb)/1000,NIgMem,e.Slow},
       })
     }
   }
 }
 return out
}
