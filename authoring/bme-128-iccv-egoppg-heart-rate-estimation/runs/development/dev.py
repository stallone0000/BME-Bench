import sys, time
sys.path[:0]=[sys.argv[1],'/tests','/workspace']
import phantom,metrics,model,post_process,sensor,numpy as np
start = time.monotonic()
all_scores = []
for i in range(12):
    scores = []
    for j in range(int(sys.argv[2])):
        video,imu,fs,ref,rate = phantom.record(i,j)
        dc,d,s,q = sensor.acquire(video,imu)
        increments = model.forward(dc,d,s,q,imu,fs)
        bvp = sensor.integrate(increments,fs)
        pred = post_process.track(bvp,fs)
        scores.append(metrics.score(bvp,pred,ref,rate,imu,fs))
    all_scores.append(np.mean(scores,axis=0))
    print(i, np.round(all_scores[-1],5),flush=True)
print('pooled',np.mean(all_scores,axis=0),'worst',np.max(all_scores,axis=0),time.monotonic()-start)
