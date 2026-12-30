class CTReconstructor:
    def __init__(self,data):
        self.p=data
    def apply_data_consistency(self,x,stage):
        x[0,0,0]=float('nan')
        return x,self.p['encoder'],0,0,1
