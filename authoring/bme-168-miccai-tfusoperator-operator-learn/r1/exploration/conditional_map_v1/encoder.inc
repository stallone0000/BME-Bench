    def frames(self, case):
        import numpy as np
        t=lambda x: torch.as_tensor(x,dtype=torch.float32)
        def coords(center):
            a=np.arange(4)*3-4.5
            r=np.stack(np.meshgrid(a,a,a,indexing='ij'),-1).reshape(64,3)
            return (r+center[:,None,:]-48)/48
        rep=lambda x: np.concatenate([x]*3)
        return tuple(map(t,(
            case['ff'].reshape(-1,1,12,12,12),
            coords(np.full((48,3),48.)),
            rep(case['ct'])[:,None],
            coords(rep(case['skull_center'])),
            np.repeat(case['hz'],16),rep(case['pos']),rep(case['axis']))))
