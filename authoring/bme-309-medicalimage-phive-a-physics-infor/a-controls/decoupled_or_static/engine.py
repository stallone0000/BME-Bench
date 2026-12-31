from Model import Encoder_Model, initialize


class Engine:
    def predict_ensembles(self,y,tissue,gain,sigma):
        x,w,k = initialize(y,gain,sigma)
        model = Encoder_Model(k)
        z,logvar = model.forward(y,tissue,gain,sigma,x,w)
        return [(1., k, z, logvar)]
