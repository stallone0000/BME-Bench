        import numpy as np
        return np.column_stack([np.maximum(0.,x-15.),np.zeros((len(x),2))])
