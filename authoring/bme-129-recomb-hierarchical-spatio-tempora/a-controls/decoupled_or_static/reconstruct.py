    def reconstruct(self, record):
        # Conditional mean interpolation, normalized within each packet
        p,n = record['sd'].shape
        l,K = record['length'],record['kernel']
        A = torch.eye(p,dtype=K.dtype).repeat_interleave(l,1)/l
        mean = record['mean']
        x = K @ A.T @ torch.linalg.solve(A @ K @ A.T,mean)
        x = x.reshape(p,l,n)-mean[:,None]
        x = torch.nn.functional.normalize(x,dim=1)
        return x.mT @ x, K.new_full((p-record['width']+1,),.5)
