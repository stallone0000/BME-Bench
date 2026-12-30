with open('regime_4.in') as src:
 assert int(next(src))==3600
 for name in ['left','right']:
  with open(name+'.in','w') as dst:
   print(1800,file=dst)
   for _ in range(1800):
    hdr=next(src)
    dst.write(hdr)
    l,h,n=map(int,hdr.split()[:3])
    for j in range(l*h):dst.write(next(src))
    remaining=n
    while remaining:
     row=next(src)
     dst.write(row)
     remaining-=int(row.split()[0])
    for j in range(n):dst.write(next(src))
 assert not src.read()
