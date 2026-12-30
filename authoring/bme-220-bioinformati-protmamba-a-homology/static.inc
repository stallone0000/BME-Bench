

def quantize(stream, weights):
    x = stream[:,:,0]
    result = np.rint(x).astype(np.int8) * 2
    for k in range(0,len(x),32):
        block = x[k:k+32]
        for j in range(LANES):
            gain = np.abs(block[:,j] - np.rint(block[:,j])) - .25
            ix = np.argsort(-gain)[:4]
            ix = ix[gain[ix] > 0]
            result[k+ix,j] = np.floor(block[ix,j]).astype(np.int8)*2+1
    return result
