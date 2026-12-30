    def solve(self, field):
        from scipy.optimize import minimize
        W = self.whitening_matrix
        Y = W @ field.reshape(-1,field.shape[-1]).T
        C = Y@Y.T
        def objective(x):
            B = W @ self.lead(x.reshape(1,2,3))[0]
            return np.trace(C-B@np.linalg.pinv(B)@C)
        result = minimize(objective, [0.,82.,0.,0.,115.,195.],
                          method="L-BFGS-B", bounds=[(-60,60),(53,115),(-50,50),
                                                     (-70,70),(75,170),(145,256)])
        return np.tile(result.x.reshape(2,3),(len(field),1,1)), None
