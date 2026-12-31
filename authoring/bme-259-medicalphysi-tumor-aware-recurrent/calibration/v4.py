p='solution/refine.py'
s=open(p).read().replace('m = min(shape[0], 18 if n<6 else 25)','m = min(shape[0], 19 if n<6 else 26)').replace('opt = torch.optim.LBFGS([c]', '''photo = torch.zeros(5,requires_grad=True)
            opt = torch.optim.LBFGS([c,photo]''')
s=s.replace('delta = mid[0,0]-mid[1,0]','''gain, bias, bx, by, bz = photo*.24
                corrected = (1+gain)*mid[1,0]+bias+bx*grid[...,2]+by*grid[...,1]+bz*grid[...,0]
                delta = mid[0,0]-corrected.clamp_min(0.)''').replace('cost = (q*robust).mean()','cost = (q*robust).mean()+.0001*photo.square().sum()').replace('+.012*g','+.002*g')
s=s.replace('v = fit(v,5,.8,32,.6)','v = fit(v,5,.85,41,1.4)').replace('v = fit(v,7,.46,35,.9)','v = fit(v,7,.58,50,2.4)').replace('np.exp(-.18*dist**2)','np.exp(-.21*np.maximum(dist-.65,0)**2)')
open(p,'w').write(s)
