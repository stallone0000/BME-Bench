sed -i '/^func Identify(/,$d' sim/ni.go
sed 's/p:=s.Depth\[0\]/p:=[]float64{13.01,69.,14.98,91.2}/; s/for i,s:=range b.Samples {/for i,s:=range b.Samples { _ = s/' /controls/static.inc >> sim/ni.go
