        def isolated(field):
            x = self.point(field[:,None,:,:,None])
            fine = self.stage(x,4)
            coarse = self.stage(self.merge(fine.permute(0,4,1,2,3)),2)
            codes = fine[...,0,0],coarse[...,0,:2]
            return sum(((y-t).square()*mask).flatten(1).sum(1)
                       for y,t,mask in zip(codes,data,weights))
        errors = torch.stack([isolated(base*g) for g in flips])
