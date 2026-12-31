sed -i '/^func Identify(/,$d' sim/ni.go
cat /controls/identify.inc >> sim/ni.go
cp /controls/fit.go sim/
