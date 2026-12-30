from check import *
import phantom
def observe(c,q,warp,shift):
    global actual
    actual=q,warp,shift
    return solver.render(c,q,warp,shift)
phantom.render=observe
def debug(j,rep):
    c,truth=case(75193,j,rep)
    q,warp,shift=actual
    print(c['cal'],q,truth[1].max())
    update=solver.flow.Transport.update
    def log(self,*args):
        update(self,*args)
        print(np.round(self.params(),3))
    solver.flow.Transport.update=log
    pred=solver.predict_sequence(c)
    print(np.round(np.c_[shift,pred[2],truth[1].max((1,2)),pred[4].max((1,2))],2))
    print(errors(pred,truth,c))
debug(int(sys.argv[2]),int(sys.argv[3]))
